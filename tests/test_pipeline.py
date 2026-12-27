"""Training, checkpoints and the two evaluation protocols, end to end on synthetic data."""

import gc
import json
import sys

import pytest
import torch
from fakes import FakeSeq2Seq

import eeg2text.data as data_module
import eeg2text.evaluate as evaluate_module
import eeg2text.model as model_module
import eeg2text.train as train_module
from eeg2text.data import IGNORE_INDEX, build_cache, make_loader
from eeg2text.evaluate import evaluate, format_scores, noise_like
from eeg2text.model import build_model, load_checkpoint
from eeg2text.train import run_epoch, train
from eeg2text.utils import load_json


def fake_lm(tokenizer):
    torch.manual_seed(0)
    return FakeSeq2Seq(d_model=16, vocab_size=len(tokenizer))


class SpyModel(torch.nn.Module):
    """Records the features and labels that reach the wrapped model."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.seen_features = []
        self.seen_labels = []

    def forward(self, features, mask, labels):
        self.seen_features.append(features.clone())
        self.seen_labels.append(labels.clone())
        return self.model(features, mask, labels)

    def generate(self, features, mask, **kwargs):
        self.seen_features.append(features.clone())
        return self.model.generate(features, mask, **kwargs)


def test_training_writes_checkpoints_and_steps_the_scheduler(config, tokenizer):
    build_cache(config)
    history = train(config, lm=fake_lm(tokenizer), tokenizer=tokenizer)
    output_dir = config["train"]["output_dir"]

    assert [entry["epoch"] for entry in history] == [1, 2]
    assert all(entry["train_loss"] > 0 and entry["dev_loss"] > 0 for entry in history)
    # StepLR with step_size 1 and gamma 0.5 halves the rate after every epoch.
    assert history[0]["encoder_lr"] == pytest.approx(config["train"]["encoder_lr"])
    assert history[1]["encoder_lr"] == pytest.approx(config["train"]["encoder_lr"] * 0.5)
    assert load_json(f"{output_dir}/history.json")["history"] == history

    best = torch.load(f"{output_dir}/best.pt", weights_only=True)
    last = torch.load(f"{output_dir}/last.pt", weights_only=True)
    assert best["dev_loss"] == pytest.approx(min(entry["dev_loss"] for entry in history))
    assert last["epoch"] == 2
    assert best["config"] == config
    # A frozen language model is not stored; the training statistics are.
    assert best["lm"] is None
    assert best["norm_mean"].shape == (8, 6, 3)


def test_training_loss_decreases_on_the_synthetic_data(config, tokenizer):
    config["train"].update(epochs=6, lr_step_size=10, encoder_lr=5e-3)
    config["model"]["freeze_lm"] = False
    config["train"]["lm_lr"] = 5e-3
    build_cache(config)
    history = train(config, lm=fake_lm(tokenizer), tokenizer=tokenizer)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    best = torch.load(f"{config['train']['output_dir']}/best.pt", weights_only=True)
    assert best["lm"] is not None


@pytest.mark.filterwarnings("ignore:Detected call of `lr_scheduler.step")
def test_best_checkpoint_is_the_epoch_with_the_lowest_dev_loss(config, tokenizer, monkeypatch):
    build_cache(config)
    config["train"]["epochs"] = 4
    dev_losses = iter([3.0, 1.0, 2.0, 1.5])

    def scripted_epoch(model, loader, device, optimizer=None, grad_clip=None, **kwargs):
        return 5.0 if optimizer is not None else next(dev_losses)

    monkeypatch.setattr(train_module, "run_epoch", scripted_epoch)
    train(config, lm=fake_lm(tokenizer), tokenizer=tokenizer)
    output_dir = config["train"]["output_dir"]
    best = torch.load(f"{output_dir}/best.pt", weights_only=True)
    assert (best["epoch"], best["dev_loss"]) == (2, 1.0)
    assert torch.load(f"{output_dir}/last.pt", weights_only=True)["epoch"] == 4


def test_interrupted_training_resumes_where_it_stopped(config, tokenizer, monkeypatch, tmp_path):
    build_cache(config)
    config["train"]["epochs"] = 4
    reference_config = {**config, "train": {**config["train"], "output_dir": str(tmp_path / "ref")}}
    train(reference_config, lm=fake_lm(tokenizer), tokenizer=tokenizer)
    reference = torch.load(tmp_path / "ref" / "last.pt", weights_only=True)
    assert not (tmp_path / "ref" / "resume.pt").exists()

    real_epoch = train_module.run_epoch
    training_calls = []

    def stop_in_third_epoch(model, loader, device, optimizer=None, *args, **kwargs):
        if optimizer is not None:
            training_calls.append(1)
            if len(training_calls) == 3:
                raise KeyboardInterrupt("simulated time-out")
        return real_epoch(model, loader, device, optimizer, *args, **kwargs)

    monkeypatch.setattr(train_module, "run_epoch", stop_in_third_epoch)
    with pytest.raises(KeyboardInterrupt):
        train(config, lm=fake_lm(tokenizer), tokenizer=tokenizer)
    output_dir = config["train"]["output_dir"]
    assert torch.load(f"{output_dir}/resume.pt", weights_only=True)["epoch"] == 2

    monkeypatch.setattr(train_module, "run_epoch", real_epoch)
    history = train(config, lm=fake_lm(tokenizer), tokenizer=tokenizer, resume=True)
    assert [entry["epoch"] for entry in history] == [1, 2, 3, 4]
    assert history[2]["encoder_lr"] == pytest.approx(config["train"]["encoder_lr"] * 0.25)
    resumed = torch.load(f"{output_dir}/last.pt", weights_only=True)
    for name, value in reference["encoder"].items():
        assert torch.allclose(resumed["encoder"][name].float(), value.float(), atol=1e-6), name
    assert not (tmp_path / "outputs" / "resume.pt").exists()


def test_max_batches_limits_an_epoch(config, tokenizer):
    build_cache(config)
    loader = make_loader(config, "train", tokenizer, batch_size=2)
    spy = SpyModel(build_model(config, fake_lm(tokenizer)))
    run_epoch(spy, loader, torch.device("cpu"), max_batches=2)
    assert len(spy.seen_labels) == 2 < len(loader)


def test_labels_reaching_the_model_are_padded_with_minus_100(config, tokenizer):
    build_cache(config)
    loader = make_loader(config, "train", tokenizer, batch_size=8)
    spy = SpyModel(build_model(config, fake_lm(tokenizer)))
    loss = run_epoch(spy, loader, torch.device("cpu"))
    assert loss > 0
    seen = torch.cat([labels.flatten() for labels in spy.seen_labels])
    assert (seen == IGNORE_INDEX).any()
    assert (seen != tokenizer.pad_token_id).all()


def test_checkpoint_round_trip(config, tokenizer):
    build_cache(config)
    lm = fake_lm(tokenizer)
    train(config, lm=lm, tokenizer=tokenizer)
    path = f"{config['train']['output_dir']}/best.pt"
    model, returned_tokenizer, checkpoint = load_checkpoint(
        path, torch.device("cpu"), lm=fake_lm(tokenizer), tokenizer=tokenizer
    )
    assert returned_tokenizer is tokenizer
    assert not model.training
    for name, value in checkpoint["encoder"].items():
        assert torch.equal(model.encoder.state_dict()[name], value)
    with pytest.raises(FileNotFoundError, match="eeg2text.train"):
        load_checkpoint("missing/best.pt", torch.device("cpu"), lm=lm, tokenizer=tokenizer)


def test_free_running_evaluation_calls_generate_and_never_sees_the_labels(config, tokenizer):
    build_cache(config)
    lm = fake_lm(tokenizer)
    model = SpyModel(build_model(config, lm))
    loader = make_loader(config, "test", tokenizer, batch_size=4)
    scores, predictions = evaluate(
        model, loader, tokenizer, torch.device("cpu"), generation={"num_beams": 2, "max_length": 8}
    )
    assert lm.generate_calls == len(loader)
    assert lm.forward_calls == 0
    assert model.seen_labels == []
    assert lm.last_generate_kwargs == {"num_beams": 2, "max_length": 8}
    assert scores["decoding"] == "free_generation"
    assert scores["inputs"] == "eeg"
    assert scores["comparable_with_free_generation"] is True
    assert scores["num_sentences"] == len(loader.dataset) == len(predictions)
    assert [p["reference"] for p in predictions] == [s["text"] for s in loader.dataset.samples]
    for name in ("bleu1", "bleu2", "bleu3", "bleu4"):
        assert 0.0 <= scores[name] <= 1.0
    for name in ("rouge1", "rouge2", "rougeL"):
        assert set(scores[name]) == {"precision", "recall", "f1"}


def test_teacher_forced_evaluation_does_not_generate_and_is_labelled(config, tokenizer):
    build_cache(config)
    lm = fake_lm(tokenizer)
    model = SpyModel(build_model(config, lm))
    loader = make_loader(config, "test", tokenizer, batch_size=4)
    scores, predictions = evaluate(
        model, loader, tokenizer, torch.device("cpu"), teacher_forcing=True
    )
    assert lm.generate_calls == 0
    assert lm.forward_calls == len(loader)
    assert len(model.seen_labels) == len(loader)
    assert scores["decoding"] == "teacher_forced"
    assert scores["comparable_with_free_generation"] is False
    assert "NOT comparable" in scores["note"]
    text = format_scores(scores)
    assert "teacher_forced" in text and "NOT comparable" in text
    # Predictions are cut to the length of the target (its words plus the end token).
    for pair in predictions:
        assert len(pair["prediction"].split()) <= len(pair["reference"].split()) + 1


def test_teacher_forcing_rewards_a_model_that_ignores_its_input():
    """A contrived case showing why teacher-forced scores are not comparable.

    Under teacher forcing the decoder is given the previous reference token at every step. A
    "model" that only repeats that token, and never looks at the EEG features, still gets
    credit wherever the reference repeats a word.
    """

    class CopyPreviousToken(torch.nn.Module):
        def forward(self, features, mask, labels):
            previous = labels.masked_fill(labels == IGNORE_INDEX, 0)
            previous = torch.cat([torch.zeros_like(previous[:, :1]), previous[:, :-1]], dim=1)
            logits = torch.nn.functional.one_hot(previous, 50).float()
            return type("Output", (), {"logits": logits, "loss": torch.tensor(0.0)})()

    class Tokens:
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(f"w{int(i)}" for i in ids)

    labels = torch.tensor([[7, 7, 7, 9, 9, IGNORE_INDEX]])
    batch = {
        "features": torch.zeros(1, 6, 8, 6, 3),
        "mask": torch.ones(1, 6, dtype=torch.long),
        "labels": labels,
        "texts": ["w7 w7 w7 w9 w9"],
    }
    scores, predictions = evaluate(
        CopyPreviousToken(), [batch], Tokens(), torch.device("cpu"), teacher_forcing=True
    )
    # Reference tokens 7 7 7 9 9 shifted right by one: 0 7 7 7 9. Four of the five predicted
    # words (three w7 and one w9) are in the reference, so ROUGE-1 P = R = F1 = 4/5.
    assert predictions[0]["prediction"] == "w0 w7 w7 w7 w9"
    assert scores["rouge1"]["f1"] == pytest.approx(0.8)
    assert scores["decoding"] == "teacher_forced"


def test_noise_like_keeps_shape_and_padding():
    features = torch.randn(3, 6, 8, 6, 3)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
    features = features * mask.view(3, 6, 1, 1, 1)
    noise = noise_like(features, mask, torch.Generator().manual_seed(1))
    assert noise.shape == features.shape and noise.dtype == features.dtype
    assert torch.count_nonzero(noise[0, 2:]) == 0 and torch.count_nonzero(noise[1, 4:]) == 0
    assert not torch.allclose(noise, features)
    assert float(noise[2].std()) == pytest.approx(1.0, abs=0.1)
    again = noise_like(features, mask, torch.Generator().manual_seed(1))
    assert torch.equal(noise, again)


@pytest.mark.parametrize("teacher_forcing", [False, True])
def test_noise_baseline_replaces_the_eeg_features(config, tokenizer, teacher_forcing):
    build_cache(config)
    loader = make_loader(config, "test", tokenizer, batch_size=4)
    model = SpyModel(build_model(config, fake_lm(tokenizer)))
    scores, predictions = evaluate(
        model,
        loader,
        tokenizer,
        torch.device("cpu"),
        teacher_forcing=teacher_forcing,
        noise_baseline=True,
    )
    assert scores["inputs"] == "gaussian_noise"
    assert len(predictions) == len(loader.dataset)
    for seen, batch in zip(model.seen_features, loader):
        assert seen.shape == batch["features"].shape
        assert not torch.allclose(seen, batch["features"])
        padded = batch["mask"] == 0
        assert torch.count_nonzero(seen[padded]) == 0


def test_limit_scores_only_the_first_sentences(config, tokenizer):
    build_cache(config)
    loader = make_loader(config, "train", tokenizer, batch_size=4)
    model = build_model(config, fake_lm(tokenizer))
    scores, predictions = evaluate(model, loader, tokenizer, torch.device("cpu"), limit=6)
    assert scores["num_sentences"] == len(predictions) == 6


def test_loader_rejects_a_cache_built_with_other_settings(config, tokenizer):
    build_cache(config)
    config["data"]["max_words"] = 7
    with pytest.raises(ValueError, match="different data settings"):
        make_loader(config, "train", tokenizer, batch_size=4)


def test_command_line_entry_points(config, tokenizer, tmp_path, monkeypatch, capsys):
    """Run the three CLIs as a user would, with the language-model download replaced by a fake."""
    import yaml

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def load_fake(name):
        return fake_lm(tokenizer), tokenizer

    monkeypatch.setattr(train_module, "load_language_model", load_fake)
    monkeypatch.setattr(model_module, "load_language_model", load_fake)

    monkeypatch.setattr(sys, "argv", ["eeg2text.data", "--config", str(config_path)])
    data_module.main()
    report = json.loads(capsys.readouterr().out)
    assert report["overlap"]["test_sentences_also_in_train"] == 0

    monkeypatch.setattr(sys, "argv", ["eeg2text.train", "--config", str(config_path)])
    train_module.main()
    assert "saved best checkpoint" in capsys.readouterr().out
    checkpoint = f"{config['train']['output_dir']}/best.pt"

    monkeypatch.setattr(sys, "argv", ["eeg2text.evaluate", "--checkpoint", checkpoint])
    evaluate_module.main()
    output = capsys.readouterr().out
    assert "decoding: free_generation   inputs: eeg" in output
    free = load_json(f"{config['train']['output_dir']}/metrics_free_generation_test.json")
    assert free["subset"] == "test" and free["decoding"] == "free_generation"

    monkeypatch.setattr(
        sys,
        "argv",
        ["eeg2text.evaluate", "--checkpoint", checkpoint, "--teacher-forcing", "--noise-baseline"],
    )
    evaluate_module.main()
    output = capsys.readouterr().out
    assert "NOT comparable" in output
    forced = load_json(f"{config['train']['output_dir']}/metrics_teacher_forced_noise_test.json")
    assert forced["decoding"] == "teacher_forced" and forced["inputs"] == "gaussian_noise"
    lines = (tmp_path / "outputs" / "predictions_teacher_forced_noise_test.jsonl").read_text(
        encoding="utf-8"
    )
    assert len(lines.splitlines()) == forced["num_sentences"]

    # Evaluating against a cache rebuilt with another split is refused. Collecting garbage
    # first closes the memory maps of the previous run so Windows lets the files be rewritten.
    gc.collect()
    monkeypatch.setattr(
        sys, "argv", ["eeg2text.data", "--config", str(config_path), "--split", "index"]
    )
    data_module.main()
    monkeypatch.setattr(sys, "argv", ["eeg2text.evaluate", "--checkpoint", checkpoint])
    with pytest.raises(RuntimeError, match="normalisation statistics"):
        evaluate_module.main()

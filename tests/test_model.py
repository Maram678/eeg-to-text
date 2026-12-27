"""Encoder shapes, the language-model wrapper, the optimizer and the shipped configurations."""

from pathlib import Path

import pytest
import torch
from fakes import BANDS, MEASURES, NUM_CHANNELS, FakeSeq2Seq, make_config

from eeg2text.model import (
    EEGEncoder,
    EEGToText,
    build_model,
    lm_hidden_size,
    load_language_model,
)
from eeg2text.train import build_optimizer, trainable_parameters
from eeg2text.utils import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
MAX_WORDS = 6


def small_encoder(output_dim, **kwargs):
    settings = {
        "max_words": MAX_WORDS,
        "num_bands": len(BANDS),
        "num_channels": NUM_CHANNELS,
        "num_measures": len(MEASURES),
        "conv_channels": (2, 3),
        "cnn_output_dim": 4,
        "transformer_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "dropout": 0.0,
    }
    settings.update(kwargs)
    return EEGEncoder(output_dim, **settings)


def batch(batch_size=3, lengths=(2, 4, 3)):
    features = torch.randn(batch_size, MAX_WORDS, len(BANDS), NUM_CHANNELS, len(MEASURES))
    mask = torch.zeros(batch_size, MAX_WORDS, dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1
        features[row, length:] = 0
    return features, mask


@pytest.mark.parametrize("hidden_size", [16, 24])
@pytest.mark.parametrize("training", [True, False])
def test_encoder_output_matches_the_language_model_hidden_size(hidden_size, training):
    lm = FakeSeq2Seq(d_model=hidden_size)
    config = make_config(Path("unused"), [])
    model = build_model(config, lm).train(training)
    features, mask = batch()
    embeddings = model.encoder(features, mask)
    # One embedding per mask position, even though every sentence is shorter than max_words.
    assert embeddings.shape == (3, MAX_WORDS, hidden_size)
    assert lm_hidden_size(lm) == hidden_size
    assert torch.isfinite(embeddings).all()
    with torch.no_grad():
        assert model.encoder(features, mask).shape == (3, MAX_WORDS, hidden_size)
    output = model(features, mask, torch.tensor([[3, 4, 1], [5, 1, -100], [6, 7, 1]]))
    assert output.logits.shape[:2] == (3, 3)
    assert torch.isfinite(output.loss)


def test_projection_is_required_when_widths_differ():
    with pytest.raises(ValueError, match="hidden size"):
        small_encoder(16, projection=False)
    encoder = small_encoder(8, projection=False)
    features, mask = batch()
    assert encoder(features, mask).shape == (3, MAX_WORDS, 8)


def test_encoder_rejects_a_wrong_number_of_word_positions():
    encoder = small_encoder(16)
    features, mask = batch()
    with pytest.raises(ValueError, match="word positions"):
        encoder(features[:, :4], mask[:, :4])


def test_every_word_position_has_its_own_cnn_and_adapter():
    encoder = small_encoder(16)
    assert len(encoder.cnns) == MAX_WORDS
    assert len(encoder.adapters) == MAX_WORDS
    assert encoder.cnns[0].fc.weight is not encoder.cnns[1].fc.weight
    assert encoder.cnns[0].fc.in_features == 3 * len(BANDS) * NUM_CHANNELS


def test_padded_positions_do_not_change_the_real_ones():
    encoder = small_encoder(16).eval()
    features, mask = batch(batch_size=1, lengths=(3,))
    changed = features.clone()
    changed[:, 3:] = torch.randn_like(changed[:, 3:])
    with torch.no_grad():
        a = encoder(features, mask)
        b = encoder(changed, mask)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5)


def test_frozen_language_model_is_excluded_from_the_optimizer():
    config = make_config(Path("unused"), [])
    model = build_model(config, FakeSeq2Seq(d_model=16))
    assert all(not p.requires_grad for p in model.lm.parameters())
    optimizer = build_optimizer(model, config["train"])
    in_optimizer = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == config["train"]["encoder_lr"]
    assert not in_optimizer & {id(p) for p in model.lm.parameters()}


@pytest.mark.parametrize("freeze_lm", [True, False])
def test_every_trainable_parameter_is_in_the_optimizer_once(freeze_lm):
    config = make_config(Path("unused"), [], model={"freeze_lm": freeze_lm})
    model = build_model(config, FakeSeq2Seq(d_model=16))
    optimizer = build_optimizer(model, config["train"])
    optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(optimized) == len(set(optimized))
    assert set(optimized) == {id(p) for p in model.parameters() if p.requires_grad}

    # The notebooks left these two modules out of the optimizer.
    named = dict(model.named_parameters())
    encoder_group = {id(p) for p in optimizer.param_groups[0]["params"]}
    for name in (
        "encoder.projection.0.weight",
        "encoder.projection.2.weight",
        "encoder.input_norm.weight",
        "encoder.cnns.5.fc.weight",
        "encoder.adapters.0.fc.weight",
        "encoder.transformer.layers.0.linear1.weight",
    ):
        assert id(named[name]) in encoder_group, name

    if freeze_lm:
        assert trainable_parameters(model)[1] == []
    else:
        assert len(optimizer.param_groups) == 2
        assert optimizer.param_groups[1]["lr"] == config["train"]["lm_lr"]
        assert {id(p) for p in optimizer.param_groups[1]["params"]} == {
            id(p) for p in model.lm.parameters()
        }


def test_a_training_step_updates_the_projection_and_not_the_frozen_lm():
    torch.manual_seed(0)
    config = make_config(Path("unused"), [])
    model = build_model(config, FakeSeq2Seq(d_model=16)).train()
    optimizer = build_optimizer(model, config["train"])
    projection_before = model.encoder.projection[0].weight.detach().clone()
    lm_before = model.lm.head.weight.detach().clone()
    features, mask = batch()
    loss = model(features, mask, torch.tensor([[3, 4, 1], [5, 1, -100], [6, 7, 1]])).loss
    loss.backward()
    optimizer.step()
    assert not torch.equal(model.encoder.projection[0].weight, projection_before)
    assert torch.equal(model.lm.head.weight, lm_before)


def test_generate_passes_embeddings_and_options_to_the_language_model():
    lm = FakeSeq2Seq(d_model=16, generated_tokens=5)
    model = EEGToText(lm, small_encoder(16)).eval()
    features, mask = batch()
    generated = model.generate(features, mask, num_beams=3, max_length=7)
    assert generated.shape == (3, 5)
    assert lm.generate_calls == 1 and lm.forward_calls == 0
    assert lm.last_inputs_embeds.shape == (3, MAX_WORDS, 16)
    assert lm.last_generate_kwargs == {"num_beams": 3, "max_length": 7}


def test_shipped_configurations_match_the_notebooks_and_their_language_models():
    default = load_config(CONFIG_DIR / "default.yaml")
    bart_base = load_config(CONFIG_DIR / "bart_base.yaml")
    bart_large = load_config(CONFIG_DIR / "bart_large.yaml")
    assert default["model"]["lm_name"] == "t5-large"
    assert bart_base["model"]["lm_name"] == "facebook/bart-base"
    assert bart_large["model"]["lm_name"] == "facebook/bart-large"
    # Values not overridden are inherited from default.yaml.
    for config in (bart_base, bart_large):
        assert "base" not in config
        assert config["data"] == default["data"]
        assert config["model"]["num_layers"] == 4
        assert config["train"]["lr_step_size"] == 5
    # Published hidden sizes of the three language models.
    hidden = {"t5-large": 1024, "facebook/bart-base": 768, "facebook/bart-large": 1024}
    for config in (default, bart_base, bart_large):
        model_cfg = config["model"]
        if not model_cfg["projection"]:
            assert model_cfg["transformer_dim"] == hidden[model_cfg["lm_name"]]
        assert model_cfg["transformer_dim"] % model_cfg["num_heads"] == 0
    assert bart_large["model"]["freeze_lm"] is False
    assert default["data"]["split"] == "dedup"


@pytest.mark.parametrize("name", ["default", "bart_base", "bart_large"])
def test_shipped_configurations_build_at_the_real_feature_size(name):
    """Full-size encoder (50 words, 8 bands, 105 channels) around a stand-in language model."""
    hidden = {"t5-large": 1024, "facebook/bart-base": 768, "facebook/bart-large": 1024}
    config = load_config(CONFIG_DIR / f"{name}.yaml")
    lm = FakeSeq2Seq(d_model=hidden[config["model"]["lm_name"]], vocab_size=10)
    model = build_model(config, lm).eval()
    features = torch.zeros(2, 50, 8, 105, 3)
    mask = torch.zeros(2, 50, dtype=torch.long)
    features[0, :7] = torch.randn(7, 8, 105, 3)
    features[1, :21] = torch.randn(21, 8, 105, 3)
    mask[0, :7] = 1
    mask[1, :21] = 1
    with torch.no_grad():
        embeddings = model.encoder(features, mask)
    assert embeddings.shape == (2, 50, lm.config.d_model)
    assert len(model.encoder.cnns) == 50


def test_language_model_is_loaded_in_float32(monkeypatch):
    """A checkpoint stored in half precision must not reach the float32 encoder as half."""
    import sys
    from types import SimpleNamespace

    class AutoModelForSeq2SeqLM:
        @staticmethod
        def from_pretrained(name):
            return FakeSeq2Seq(d_model=16, vocab_size=10).half()

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            return "tokenizer"

    fake = SimpleNamespace(AutoModelForSeq2SeqLM=AutoModelForSeq2SeqLM, AutoTokenizer=AutoTokenizer)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    lm, tokenizer = load_language_model("facebook/bart-large")
    assert tokenizer == "tokenizer"
    assert all(parameter.dtype == torch.float32 for parameter in lm.parameters())

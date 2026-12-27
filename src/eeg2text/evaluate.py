"""Evaluate a trained model on held-out sentences.

The reported protocol is free-running generation: the model receives only the EEG features and
produces the sentence with beam search. `--teacher-forcing` reproduces the protocol of the
team's notebooks, where the decoder is fed the reference tokens and the prediction is the argmax
of the logits; its output is labelled as such because those scores are not comparable with
free-generation scores.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from eeg2text.data import IGNORE_INDEX, make_loader
from eeg2text.metrics import score_texts
from eeg2text.model import load_checkpoint
from eeg2text.utils import get_device, save_json

TEACHER_FORCING_NOTE = (
    "Teacher-forced: the decoder received the reference tokens as input and the prediction was "
    "cut to the reference length. These scores are NOT comparable with free-generation scores "
    "and do not measure decoding from EEG alone."
)
FREE_GENERATION_NOTE = "Free-running generation: the model received only the input features."


def noise_like(features, mask, generator=None):
    """Gaussian noise with the shape of `features`, zero at padded word positions.

    The normalised EEG features have roughly zero mean and unit variance per element, so standard
    normal noise is on the same scale. The attention mask is unchanged, which means the number
    of words in each sentence is still visible to the model.
    """
    noise = torch.randn(features.shape, generator=generator, dtype=features.dtype)
    return noise * mask.view(*mask.shape, 1, 1, 1).to(noise.dtype)


def decode_teacher_forced(model, features, mask, labels, tokenizer):
    """The notebooks' protocol: argmax of the logits of a forward pass that is given the labels."""
    predicted = model(features, mask, labels).logits.argmax(dim=-1)
    return [
        tokenizer.decode(ids[label != IGNORE_INDEX], skip_special_tokens=True)
        for ids, label in zip(predicted, labels)
    ]


def decode_free(model, features, mask, tokenizer, generation):
    """Generate from the input features only."""
    generated = model.generate(features, mask, **generation)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


@torch.no_grad()
def evaluate(
    model,
    loader,
    tokenizer,
    device,
    generation=None,
    teacher_forcing=False,
    noise_baseline=False,
    seed=0,
    limit=None,
    log_every=0,
):
    """Score a model on a loader. Returns (scores, predictions).

    `scores` records the decoding protocol and the kind of input next to the metrics, so a
    teacher-forced or noise-input result cannot be mistaken for a free-generation EEG result.
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    references, hypotheses = [], []
    start = time.time()
    for step, batch in enumerate(loader, start=1):
        features, mask = batch["features"], batch["mask"]
        if noise_baseline:
            features = noise_like(features, mask, generator)
        features, mask = features.to(device), mask.to(device)
        if teacher_forcing:
            labels = batch["labels"].to(device)
            hypotheses += decode_teacher_forced(model, features, mask, labels, tokenizer)
        else:
            hypotheses += decode_free(model, features, mask, tokenizer, generation or {})
        references += batch["texts"]
        if log_every and step % log_every == 0:
            print(
                f"  evaluated {len(references)} sentences in {time.time() - start:.0f}s", flush=True
            )
        if limit and len(references) >= limit:
            references, hypotheses = references[:limit], hypotheses[:limit]
            break

    scores = {
        "decoding": "teacher_forced" if teacher_forcing else "free_generation",
        "inputs": "gaussian_noise" if noise_baseline else "eeg",
        "comparable_with_free_generation": not teacher_forcing,
        "note": TEACHER_FORCING_NOTE if teacher_forcing else FREE_GENERATION_NOTE,
    }
    if not teacher_forcing:
        scores["generation"] = dict(generation or {})
    scores["seconds"] = round(time.time() - start, 1)
    scores.update(score_texts(references, hypotheses))
    predictions = [
        {"reference": reference, "prediction": hypothesis}
        for reference, hypothesis in zip(references, hypotheses)
    ]
    return scores, predictions


def format_scores(scores):
    """Render scores as text, as percentages, with the protocol stated first."""
    header = (
        f"decoding: {scores['decoding']}   inputs: {scores['inputs']}   "
        f"sentences: {scores['num_sentences']}"
    )
    lines = [header, scores["note"]]
    lines.append("  ".join(f"BLEU-{n}: {100 * scores[f'bleu{n}']:.2f}" for n in range(1, 5)))
    for name in ("rouge1", "rouge2", "rougeL"):
        value = scores[name]
        lines.append(
            f"{name.upper()}  P: {100 * value['precision']:.2f}  R: {100 * value['recall']:.2f}  "
            f"F1: {100 * value['f1']:.2f}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate an EEG-to-text checkpoint")
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--subset", choices=("test", "dev"), default="test")
    parser.add_argument(
        "--teacher-forcing",
        action="store_true",
        help="reproduce the notebooks' protocol (decoder sees the reference); not comparable",
    )
    parser.add_argument(
        "--noise-baseline",
        action="store_true",
        help="replace the EEG features with Gaussian noise of the same shape",
    )
    parser.add_argument("--cache-dir", help="feature cache, if it moved since training")
    parser.add_argument("--num-beams", type=int, help="override eval.num_beams")
    parser.add_argument("--limit", type=int, help="score only the first N sentences")
    parser.add_argument(
        "--batch-size",
        type=int,
        help="override eval.batch_size (memory only; every sentence is decoded on its own)",
    )
    parser.add_argument("--log-every", type=int, default=0, help="print progress every N batches")
    parser.add_argument("--show", type=int, default=5, help="number of example pairs to print")
    args = parser.parse_args()

    device = get_device()
    model, tokenizer, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    if args.cache_dir:
        config["data"]["cache_dir"] = args.cache_dir
    eval_cfg = config["eval"]
    batch_size = args.batch_size or eval_cfg["batch_size"]
    loader = make_loader(config, args.subset, tokenizer, batch_size)
    trained_mean = checkpoint["norm_mean"].cpu()
    cached_mean = loader.dataset.mean
    if cached_mean.shape != trained_mean.shape or not torch.allclose(cached_mean, trained_mean):
        raise RuntimeError(
            "The normalisation statistics in the cache differ from those the model was trained "
            "with. The cache was rebuilt after training; evaluate with the original cache."
        )

    generation = {
        "num_beams": args.num_beams or eval_cfg["num_beams"],
        "max_length": eval_cfg["max_length"],
        "early_stopping": eval_cfg["early_stopping"],
    }
    scores, predictions = evaluate(
        model,
        loader,
        tokenizer,
        device,
        generation=generation,
        teacher_forcing=args.teacher_forcing,
        noise_baseline=args.noise_baseline,
        seed=config["seed"],
        limit=args.limit,
        log_every=args.log_every,
    )
    scores["subset"] = args.subset
    scores["checkpoint_epoch"] = checkpoint["epoch"]
    scores["batch_size"] = batch_size
    print(format_scores(scores))
    for pair in predictions[: args.show]:
        print(f"\nreference:  {pair['reference']}\nprediction: {pair['prediction']}")

    name = scores["decoding"] + ("_noise" if args.noise_baseline else "") + f"_{args.subset}"
    output_dir = Path(args.checkpoint).parent
    save_json(output_dir / f"metrics_{name}.json", scores)
    with open(output_dir / f"predictions_{name}.jsonl", "w", encoding="utf-8") as file:
        for pair in predictions:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"\nSaved metrics_{name}.json and predictions_{name}.jsonl to {output_dir}")


if __name__ == "__main__":
    main()

"""Draw the README figures from the result files under results/.

    python scripts/plot_results.py

Reads `results/<configuration>/metrics_*.json` and `history.json`, and writes
`assets/eeg_vs_noise.png` and `assets/loss_curves.png`. When the full prediction files
(`predictions_*.jsonl`, not kept in git) are present, it also writes `examples_first5.json`:
the first five test sentences in file order with the EEG and noise-input predictions.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
NAMES = {
    "default": "T5-large (default)",
    "bart_base": "BART-base",
    "bart_large": "BART-large",
    "improved_bart_base": "BART-base, improved training",
    "improved_default": "T5-large, improved training",
}
METRICS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1"]
EEG_COLOR, NOISE_COLOR = "#257de0", "#f47230"


def load(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def metric_values(scores):
    values = [scores[f"bleu{n}"] for n in range(1, 5)]
    values += [scores[name]["f1"] for name in ("rouge1", "rouge2", "rougeL")]
    return [100 * value for value in values]


def configurations():
    found = []
    for name in NAMES:
        folder = RESULTS / name
        if (folder / "metrics_free_generation_test.json").is_file() and (
            folder / "metrics_free_generation_noise_test.json"
        ).is_file():
            found.append(name)
    return found


def plot_scores(names):
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 2.6 * len(names) + 0.6), squeeze=False)
    width = 0.38
    for ax, name in zip(axes[:, 0], names):
        eeg = metric_values(load(RESULTS / name / "metrics_free_generation_test.json"))
        noise = metric_values(load(RESULTS / name / "metrics_free_generation_noise_test.json"))
        positions = range(len(METRICS))
        ax.bar([p - width / 2 for p in positions], eeg, width, color=EEG_COLOR, label="EEG input")
        ax.bar(
            [p + width / 2 for p in positions],
            noise,
            width,
            color=NOISE_COLOR,
            label="Gaussian noise input",
        )
        for p, (a, b) in enumerate(zip(eeg, noise)):
            ax.text(p - width / 2, a, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
            ax.text(p + width / 2, b, f"{b:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(list(positions), METRICS, fontsize=8)
        ax.set_ylabel("score (%)")
        ax.set_title(f"{NAMES[name]}: free generation on the test subset", fontsize=10)
        ax.set_ylim(0, max(eeg + noise) * 1.2 + 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ASSETS / "eeg_vs_noise.png", dpi=110)
    plt.close(fig)


def plot_losses(names):
    names = [name for name in names if (RESULTS / name / "history.json").is_file()]
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.2), squeeze=False)
    for ax, name in zip(axes[0], names):
        history = load(RESULTS / name / "history.json")["history"]
        epochs = [entry["epoch"] for entry in history]
        ax.plot(epochs, [e["train_loss"] for e in history], color=EEG_COLOR, lw=2, label="train")
        ax.plot(epochs, [e["dev_loss"] for e in history], color=NOISE_COLOR, lw=2, label="dev")
        best = min(history, key=lambda entry: entry["dev_loss"])
        ax.plot(best["epoch"], best["dev_loss"], "o", color=NOISE_COLOR, ms=6)
        ax.set_title(NAMES[name], fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy loss per token")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#dddddd", linewidth=0.6)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "loss_curves.png", dpi=110)
    plt.close(fig)


def write_examples(names, count=5):
    """First `count` test sentences in file order: a fixed rule, not a selection."""
    for name in names:
        folder = RESULTS / name
        eeg_file = folder / "predictions_free_generation_test.jsonl"
        noise_file = folder / "predictions_free_generation_noise_test.jsonl"
        if not (eeg_file.is_file() and noise_file.is_file()):
            continue
        with open(eeg_file, encoding="utf-8") as a, open(noise_file, encoding="utf-8") as b:
            eeg = [json.loads(line) for line, _ in zip(a, range(count))]
            noise = [json.loads(line) for line, _ in zip(b, range(count))]
        examples = [
            {"reference": x["reference"], "eeg": x["prediction"], "noise": y["prediction"]}
            for x, y in zip(eeg, noise)
        ]
        with open(folder / "examples_first5.json", "w", encoding="utf-8") as file:
            json.dump(
                {"rule": "first five test sentences in file order", "examples": examples},
                file,
                indent=2,
                ensure_ascii=False,
            )


def main():
    ASSETS.mkdir(exist_ok=True)
    names = configurations()
    if not names:
        raise SystemExit("no result files found under results/")
    write_examples(names)
    plot_scores(names)
    plot_losses(names)
    print("configurations:", ", ".join(names))


if __name__ == "__main__":
    main()

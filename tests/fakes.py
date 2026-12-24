"""Synthetic stand-ins used by the tests: ZuCo-style records, a tokenizer and a seq2seq model.

Nothing here is downloaded. The record layout follows the pickles written by the Wang and Ji
preprocessing: subject -> list of sentences, each with `content`, `word` (a list of words with
`word_level_EEG[measure][measure + band]`) and `sentence_level_EEG['mean' + band]`.
"""

import pickle
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BANDS = ["_t1", "_t2", "_a1", "_a2", "_b1", "_b2", "_g1", "_g2"]
MEASURES = ["FFD", "TRT", "GD"]
NUM_CHANNELS = 6

# Task A has ten distinct sentences. With the 80/10/10 rule: A0-A7 train, A8 dev, A9 test.
TASK_A = [f"alpha{i} reads the text" + (" again" if i % 2 else "") for i in range(10)]
# Task B repeats three sentences of task A at positions where the split by position puts them
# in a different subset than in task A (A9: test in A, train in B; A0: train in A, dev in B, with
# different case and spacing; A1: train in A, test in B).
TASK_B = [
    TASK_A[9],
    *[f"beta{i} writes new words" for i in range(1, 8)],
    TASK_A[0].upper().replace(" ", "  "),
    TASK_A[1],
]


def make_word(rng, content, num_channels=105, offset=0.0):
    """One fixated word with random band features for every eye-tracking measure."""
    return {
        "content": content,
        "nFixations": 1,
        "word_level_EEG": {
            measure: {measure + band: rng.normal(size=num_channels) + offset for band in BANDS}
            for measure in MEASURES
        },
    }


def make_sentence(rng, text, num_channels=105, offset=0.0):
    """One sentence record whose words are the whitespace-separated tokens of `text`."""
    return {
        "content": text,
        "word": [make_word(rng, word, num_channels, offset) for word in text.split()],
        "sentence_level_EEG": {"mean" + band: rng.normal(size=num_channels) for band in BANDS},
    }


def make_task(rng, texts, subjects=("S1", "S2", "S3"), num_channels=105, offsets=None):
    """A task file: every subject reads the same sentences in the same order."""
    offsets = offsets or [0.0] * len(texts)
    return {
        subject: [
            make_sentence(rng, text, num_channels, offset) for text, offset in zip(texts, offsets)
        ]
        for subject in subjects
    }


def write_task(path, task):
    """Pickle a task dictionary the way the real task files are stored."""
    with open(path, "wb") as handle:
        pickle.dump(task, handle)
    return path


class FakeTokenizer:
    """Whitespace tokenizer with a fixed vocabulary, mimicking the Hugging Face call interface."""

    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2

    def __init__(self, texts):
        words = sorted({word for text in texts for word in text.lower().split()})
        self.words = ["<pad>", "</s>", "<unk>", *words]
        self.ids = {word: index for index, word in enumerate(self.words)}

    def __len__(self):
        return len(self.words)

    def _encode(self, text):
        ids = [self.ids.get(word, self.unk_token_id) for word in text.lower().split()]
        return [*ids, self.eos_token_id]

    def __call__(self, texts, padding=True, truncation=True, max_length=None, return_tensors="pt"):
        rows = [self._encode(text)[:max_length] for text in texts]
        width = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def decode(self, ids, skip_special_tokens=True):
        special = {self.pad_token_id, self.eos_token_id}
        return " ".join(self.words[int(i)] for i in ids if int(i) not in special)

    def batch_decode(self, batch, skip_special_tokens=True):
        return [self.decode(ids, skip_special_tokens) for ids in batch]


class FakeSeq2Seq(nn.Module):
    """A tiny stand-in for BART or T5 with the same `forward` and `generate` interface.

    The decoder state is the embedding of the previous token plus the mean of the encoder input
    embeddings. `forward` feeds the shifted labels as previous tokens (teacher forcing);
    `generate` feeds its own predictions. Calls are counted so tests can tell the two apart.
    """

    def __init__(self, d_model=16, vocab_size=64, generated_tokens=4):
        super().__init__()
        self.config = SimpleNamespace(d_model=d_model)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.generated_tokens = generated_tokens
        self.forward_calls = 0
        self.generate_calls = 0
        self.last_inputs_embeds = None
        self.last_generate_kwargs = None

    def _context(self, inputs_embeds, attention_mask):
        if inputs_embeds.size(-1) != self.config.d_model:
            raise ValueError("inputs_embeds do not match the language model's hidden size")
        weights = attention_mask.unsqueeze(-1).to(inputs_embeds.dtype)
        return (inputs_embeds * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(self, inputs_embeds=None, attention_mask=None, labels=None):
        self.forward_calls += 1
        self.last_inputs_embeds = inputs_embeds
        context = self._context(inputs_embeds, attention_mask)
        previous = labels.masked_fill(labels == -100, 0)
        previous = torch.cat([torch.zeros_like(previous[:, :1]), previous[:, :-1]], dim=1)
        logits = self.head(self.embed(previous) + context.unsqueeze(1))
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(self, inputs_embeds=None, attention_mask=None, **kwargs):
        self.generate_calls += 1
        self.last_inputs_embeds = inputs_embeds
        self.last_generate_kwargs = kwargs
        context = self._context(inputs_embeds, attention_mask)
        tokens = torch.zeros((inputs_embeds.size(0), 1), dtype=torch.long)
        for _ in range(self.generated_tokens):
            logits = self.head(self.embed(tokens[:, -1]) + context)
            tokens = torch.cat([tokens, logits.argmax(dim=-1, keepdim=True)], dim=1)
        return tokens[:, 1:]


def as_array(sentence, measure_index, band_index):
    """The (words, channels) values of one measure and band, read straight from a record."""
    measure, band = MEASURES[measure_index], BANDS[band_index]
    return np.stack([word["word_level_EEG"][measure][measure + band] for word in sentence["word"]])


def make_config(tmp_path, task_files, **overrides):
    """A configuration with the same keys as configs/default.yaml and very small sizes."""
    config = {
        "seed": 0,
        "data": {
            "task_files": [str(path) for path in task_files],
            "cache_dir": str(tmp_path / "cache"),
            "eye_tracking_features": list(MEASURES),
            "bands": list(BANDS),
            "num_channels": NUM_CHANNELS,
            "max_words": 6,
            "max_target_tokens": 8,
            "split": "dedup",
            "train_fraction": 0.8,
            "dev_fraction": 0.1,
            "normalize": True,
            "norm_eps": 1e-6,
        },
        "model": {
            "lm_name": "fake",
            "freeze_lm": True,
            "conv_channels": [2, 3],
            "cnn_output_dim": 4,
            "transformer_dim": 8,
            "num_heads": 2,
            "num_layers": 1,
            "dropout": 0.0,
            "projection": True,
        },
        "train": {
            "epochs": 2,
            "batch_size": 4,
            "encoder_lr": 1e-3,
            "lm_lr": 1e-4,
            "lr_step_size": 1,
            "lr_gamma": 0.5,
            "grad_clip": 1.0,
            "num_workers": 0,
            "output_dir": str(tmp_path / "outputs"),
        },
        "eval": {"batch_size": 4, "num_beams": 2, "max_length": 8, "early_stopping": True},
    }
    for section, values in overrides.items():
        config[section].update(values)
    return config

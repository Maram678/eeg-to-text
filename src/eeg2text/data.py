"""ZuCo sample extraction, train/dev/test split, normalisation and an on-disk feature cache.

Adapted from `data.py` of the EEG-To-Text repository by Zhenhailong Wang and Heng Ji (the code
for "Open Vocabulary Electroencephalography-To-Text Decoding and Zero-shot Sentiment
Classification", AAAI 2022). Taken from that code, through the team's notebooks: the layout of the
pickled task files that is read here, the rules for skipping sentences in `extract_sentence`
(their `get_input_sample`) and the 80/10/10 split by sentence index (their `ZuCo_dataset`).

Changed by the team: each word is kept as a (bands, channels, eye-tracking measures) tensor
instead of one concatenated vector, and per-vector normalisation was replaced by global z-scoring.
Changed in this repository: the split can keep every sentence text in a single subset, the
normalisation statistics are really applied, features are cached un-padded in a memory-mapped
file, and tokenisation is done per batch so one cache serves every language model.
"""

import argparse
import json
import pickle
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eeg2text.utils import load_config, load_json, save_json

SUBSETS = ("train", "dev", "test")
IGNORE_INDEX = -100

# Typos in the ZuCo sentence strings, listed in the Wang and Ji code.
_TEXT_FIXES = (("emp11111ty", "empty"), ("film.1", "film."))


def clean_text(text):
    """Fix the known typos in ZuCo sentence strings."""
    for wrong, right in _TEXT_FIXES:
        text = text.replace(wrong, right)
    return text


def sentence_key(text):
    """Key used to decide whether two sentences are the same text (case and spacing ignored)."""
    return " ".join(clean_text(text).casefold().split())


def _word_features(word_obj, eye_tracking_features, bands, num_channels):
    """Return one word as a (bands, channels, measures) array, or None if anything is missing."""
    word_eeg = word_obj.get("word_level_EEG")
    if not word_eeg:
        return None
    per_measure = []
    for measure in eye_tracking_features:
        try:
            values = [np.asarray(word_eeg[measure][measure + band]) for band in bands]
        except KeyError:
            return None
        if any(value.shape != (num_channels,) for value in values):
            return None
        per_measure.append(np.stack(values, axis=0))
    return np.stack(per_measure, axis=2).astype(np.float32)


def _sentence_level_is_valid(sent_obj, bands):
    """The original code drops sentences whose sentence-level band means are missing or NaN."""
    sentence_eeg = sent_obj.get("sentence_level_EEG")
    if not sentence_eeg:
        return False
    try:
        values = [np.asarray(sentence_eeg["mean" + band], dtype=np.float64) for band in bands]
    except KeyError:
        return False
    return not any(np.isnan(value).any() for value in values)


def extract_sentence(sent_obj, eye_tracking_features, bands, max_words=50, num_channels=105):
    """Turn one ZuCo sentence record into its text and word-level EEG features.

    Returns `{"text": str, "features": float32 array (words, bands, channels, measures)}`, or
    None when the sentence has to be skipped: no recording, fewer than 2 or more than
    `max_words` words, invalid sentence-level EEG, or any word with missing, misshapen or NaN
    features. The features are not padded and not normalised.
    """
    if sent_obj is None:
        return None
    words = sent_obj.get("word") or []
    if len(words) < 2 or len(words) > max_words:
        return None
    if not _sentence_level_is_valid(sent_obj, bands):
        return None
    word_arrays = []
    for word_obj in words:
        array = _word_features(word_obj, eye_tracking_features, bands, num_channels)
        if array is None or np.isnan(array).any():
            return None
        word_arrays.append(array)
    return {"text": clean_text(sent_obj["content"]), "features": np.stack(word_arrays, axis=0)}


def pad_words(features, max_words):
    """Zero-pad a (words, ...) tensor to `max_words` and return it with a 1/0 attention mask."""
    num_words = features.shape[0]
    if num_words > max_words:
        raise ValueError(f"sentence has {num_words} words but max_words is {max_words}")
    padded = torch.zeros((max_words, *features.shape[1:]), dtype=features.dtype)
    padded[:num_words] = features
    mask = torch.zeros(max_words, dtype=torch.long)
    mask[:num_words] = 1
    return padded, mask


def normalize_features(features, mean, std, eps=1e-6):
    """Z-score word features with per-element statistics; `eps` keeps constant elements finite."""
    return (features - mean) / (std + eps)


class RunningStats:
    """Mean and sample standard deviation of word features, accumulated in chunks."""

    def __init__(self, shape):
        self.count = 0
        self._sum = np.zeros(shape, dtype=np.float64)
        self._sum_of_squares = np.zeros(shape, dtype=np.float64)

    def update(self, words):
        """Add an array of shape (words, *shape)."""
        words = np.asarray(words, dtype=np.float64)
        self.count += words.shape[0]
        self._sum += words.sum(axis=0)
        self._sum_of_squares += np.square(words).sum(axis=0)

    def mean_std(self):
        """Return (mean, std) as float32 arrays; std uses the n - 1 denominator like torch.std."""
        if self.count == 0:
            raise ValueError("no training words were seen, so there is nothing to normalise with")
        mean = self._sum / self.count
        if self.count < 2:
            std = np.zeros_like(mean)
        else:
            variance = (self._sum_of_squares - self.count * np.square(mean)) / (self.count - 1)
            std = np.sqrt(np.clip(variance, 0.0, None))
        return mean.astype(np.float32), std.astype(np.float32)


class SplitPlanner:
    """Assign sentences to train, dev and test, one task file at a time.

    `index` is the split of the notebooks: within each task file the first 80% of sentence
    positions are train, the next 10% dev and the rest test. The same sentence text can then be
    in different subsets when it occurs in more than one task file.

    `dedup` applies the same proportions, in the same order, to the sentence texts of a task that
    have not been seen in an earlier task. A text seen before keeps its subset, so every text is
    in exactly one subset.
    """

    def __init__(self, mode="dedup", train_fraction=0.8, dev_fraction=0.1):
        if mode not in ("dedup", "index"):
            raise ValueError(f"split must be 'dedup' or 'index', got {mode!r}")
        self.mode = mode
        self.train_fraction = train_fraction
        self.dev_fraction = dev_fraction
        self._by_key = {}
        self._num_sentences = 0

    def _subset_at(self, position, total):
        train_end = int(self.train_fraction * total)
        dev_end = train_end + int(self.dev_fraction * total)
        if position < train_end:
            return "train"
        return "dev" if position < dev_end else "test"

    def start_task(self, texts_in_order, num_sentences):
        """Prepare for a task file.

        `texts_in_order` holds the texts of all recorded sentences ordered by sentence position;
        `num_sentences` is the number of sentence positions in the file.
        """
        self._num_sentences = num_sentences
        if self.mode == "index":
            return
        new_keys = []
        seen = set()
        for text in texts_in_order:
            key = sentence_key(text)
            if key not in self._by_key and key not in seen:
                seen.add(key)
                new_keys.append(key)
        for position, key in enumerate(new_keys):
            self._by_key[key] = self._subset_at(position, len(new_keys))

    def subset(self, sentence_index, text):
        """Subset of one sentence of the current task."""
        if self.mode == "index":
            return self._subset_at(sentence_index, self._num_sentences)
        return self._by_key[sentence_key(text)]


def load_task_file(path):
    """Load one pickled ZuCo task: a dict mapping subject to a list of sentence records.

    Pickle can run code when it is loaded, so only open files you produced yourself with the
    Wang and Ji preprocessing scripts.
    """
    with open(path, "rb") as handle:
        task = pickle.load(handle)
    if not isinstance(task, dict) or not task:
        raise ValueError(f"{path} does not contain a subject -> sentences dictionary")
    return task


def _check_task_files(paths):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "ZuCo task file(s) not found: " + ", ".join(missing) + ". Create them with the "
            "preprocessing scripts of the Wang and Ji EEG-To-Text repository and set "
            "data.task_files in the configuration (see the Dataset section of the README)."
        )


def _overlap_report(keys_by_subset):
    """Count sentence texts shared between subsets (0 everywhere for the dedup split)."""
    train, dev, test = (keys_by_subset[name] for name in SUBSETS)
    return {
        "dev_sentences_also_in_train": len(dev & train),
        "test_sentences_also_in_train": len(test & train),
        "test_sentences_also_in_dev": len(test & dev),
    }


def build_cache(config, split=None, report_only=False):
    """Extract every usable sentence, split, compute training statistics and write the cache.

    The cache folder holds, per subset, a raw float32 file with the un-padded word features and a
    JSON list of samples (text, offset, number of words, task, subject, sentence position), plus
    `norm_stats.npz` (mean and standard deviation over training words only) and `meta.json`.
    Task files are processed one at a time and features are streamed to disk, so the whole
    dataset is never held in memory. With `report_only` nothing is written.

    Returns the report that is also stored in `meta.json`.
    """
    data_cfg = config["data"]
    task_files = [Path(path) for path in data_cfg["task_files"]]
    _check_task_files(task_files)
    measures = list(data_cfg["eye_tracking_features"])
    bands = list(data_cfg["bands"])
    feature_shape = (len(bands), data_cfg["num_channels"], len(measures))
    mode = split or data_cfg["split"]
    planner = SplitPlanner(mode, data_cfg["train_fraction"], data_cfg["dev_fraction"])

    cache_dir = Path(data_cfg["cache_dir"])
    samples = {name: [] for name in SUBSETS}
    word_counts = dict.fromkeys(SUBSETS, 0)
    keys = {name: set() for name in SUBSETS}
    stats = RunningStats(feature_shape)
    skipped = 0

    with ExitStack() as stack:
        handles = {}
        if not report_only:
            cache_dir.mkdir(parents=True, exist_ok=True)
            # An interrupted rebuild must not leave an old index next to new feature files.
            (cache_dir / "meta.json").unlink(missing_ok=True)
            handles = {
                name: stack.enter_context(open(cache_dir / f"{name}.bin", "wb")) for name in SUBSETS
            }
        for path in task_files:
            task = load_task_file(path)
            num_sentences = max(len(sentences) for sentences in task.values())
            planner.start_task(
                (
                    sentences[index]["content"]
                    for index in range(num_sentences)
                    for sentences in task.values()
                    if index < len(sentences) and sentences[index] is not None
                ),
                num_sentences,
            )
            for subject, sentences in task.items():
                for index, sent_obj in enumerate(sentences):
                    sample = extract_sentence(
                        sent_obj, measures, bands, data_cfg["max_words"], data_cfg["num_channels"]
                    )
                    if sample is None:
                        skipped += 1
                        continue
                    name = planner.subset(index, sample["text"])
                    features = sample["features"]
                    samples[name].append(
                        {
                            "text": sample["text"],
                            "offset": word_counts[name],
                            "num_words": int(features.shape[0]),
                            "task": path.stem,
                            "subject": str(subject),
                            "sentence_index": index,
                        }
                    )
                    word_counts[name] += int(features.shape[0])
                    keys[name].add(sentence_key(sample["text"]))
                    if name == "train":
                        stats.update(features)
                    if not report_only:
                        features.astype("<f4").tofile(handles[name])
            del task

    report = {
        "split": mode,
        "eye_tracking_features": measures,
        "bands": bands,
        "feature_shape": list(feature_shape),
        "max_words": data_cfg["max_words"],
        "task_files": [path.name for path in task_files],
        "skipped_sentences": skipped,
        "subsets": {
            name: {
                "samples": len(samples[name]),
                "words": word_counts[name],
                "unique_sentences": len(keys[name]),
            }
            for name in SUBSETS
        },
        "overlap": _overlap_report(keys),
    }
    if mode == "dedup" and any(report["overlap"].values()):
        raise RuntimeError(f"dedup split produced overlapping subsets: {report['overlap']}")
    if report_only:
        return report

    mean, std = stats.mean_std()
    np.savez(cache_dir / "norm_stats.npz", mean=mean, std=std, count=stats.count)
    for name in SUBSETS:
        save_json(cache_dir / f"{name}.json", {"samples": samples[name]})
    save_json(cache_dir / "meta.json", report)
    return report


def require_cache(cache_dir):
    """Return the path of the cache's `meta.json`, or explain how to build the cache."""
    meta_path = Path(cache_dir) / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Feature cache not found in {cache_dir}. Build it first with "
            "`python -m eeg2text.data --config <config>`."
        )
    return meta_path


class EEGTextDataset(Dataset):
    """One subset of the cache: normalised, zero-padded word features with the sentence text.

    Each item is `{"features": (max_words, bands, channels, measures), "mask": (max_words,),
    "text": str}`. Normalisation uses the training statistics stored in the cache, and padded
    word positions stay exactly zero.
    """

    def __init__(self, cache_dir, subset, normalize=True, eps=1e-6):
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
        self.cache_dir = Path(cache_dir)
        self.meta = load_json(require_cache(self.cache_dir))
        self.subset = subset
        self.samples = load_json(self.cache_dir / f"{subset}.json")["samples"]
        self.max_words = self.meta["max_words"]
        self.feature_shape = tuple(self.meta["feature_shape"])
        self.normalize = normalize
        self.eps = eps
        stats = np.load(self.cache_dir / "norm_stats.npz")
        self.mean = torch.from_numpy(stats["mean"])
        self.std = torch.from_numpy(stats["std"])
        self._words = None

    def __getstate__(self):
        # Each DataLoader worker opens its own memory map instead of receiving a copy of the data.
        state = self.__dict__.copy()
        state["_words"] = None
        return state

    def _open(self):
        if self._words is None:
            total_words = self.meta["subsets"][self.subset]["words"]
            self._words = np.memmap(
                self.cache_dir / f"{self.subset}.bin",
                dtype="<f4",
                mode="r",
                shape=(total_words, *self.feature_shape),
            )
        return self._words

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        start = sample["offset"]
        words = np.array(self._open()[start : start + sample["num_words"]])
        features = torch.from_numpy(words)
        if self.normalize:
            features = normalize_features(features, self.mean, self.std, self.eps)
        features, mask = pad_words(features, self.max_words)
        return {"features": features, "mask": mask, "text": sample["text"]}


def mask_padding(input_ids, attention_mask):
    """Return labels equal to `input_ids` with padding positions set to -100 (ignored by the loss)."""
    labels = input_ids.clone()
    labels[attention_mask == 0] = IGNORE_INDEX
    return labels


class Collator:
    """Stack EEG features and tokenise the target sentences of a batch."""

    def __init__(self, tokenizer, max_target_tokens=50):
        self.tokenizer = tokenizer
        self.max_target_tokens = max_target_tokens

    def __call__(self, batch):
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_target_tokens,
            return_tensors="pt",
        )
        return {
            "features": torch.stack([item["features"] for item in batch]),
            "mask": torch.stack([item["mask"] for item in batch]),
            "labels": mask_padding(encoded["input_ids"], encoded["attention_mask"]),
            "texts": texts,
        }


def make_loader(config, subset, tokenizer, batch_size, shuffle=False):
    """DataLoader over one cached subset."""
    data_cfg = config["data"]
    dataset = EEGTextDataset(
        data_cfg["cache_dir"], subset, normalize=data_cfg["normalize"], eps=data_cfg["norm_eps"]
    )
    expected = (
        len(data_cfg["bands"]),
        data_cfg["num_channels"],
        len(data_cfg["eye_tracking_features"]),
    )
    if dataset.feature_shape != expected or dataset.max_words != data_cfg["max_words"]:
        raise ValueError(
            f"The cache in {data_cfg['cache_dir']} was built with different data settings "
            "than the configuration. Rebuild it with `python -m eeg2text.data`."
        )
    if len(dataset) == 0:
        raise ValueError(f"The {subset} subset of the cache in {data_cfg['cache_dir']} is empty.")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config["train"]["num_workers"],
        collate_fn=Collator(tokenizer, data_cfg["max_target_tokens"]),
        pin_memory=torch.cuda.is_available(),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build the ZuCo feature cache and report the split"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--split", choices=("dedup", "index"), help="override data.split from the configuration"
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="print subset sizes and sentence overlap without writing the cache",
    )
    args = parser.parse_args()
    report = build_cache(load_config(args.config), split=args.split, report_only=args.report_only)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

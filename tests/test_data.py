"""Sample extraction, the split, normalisation, the cache and label padding."""

import copy
import pickle

import numpy as np
import pytest
import torch
from fakes import (
    BANDS,
    MEASURES,
    NUM_CHANNELS,
    TASK_A,
    TASK_B,
    as_array,
    make_config,
    make_sentence,
    make_task,
    write_task,
)

from eeg2text.data import (
    SUBSETS,
    Collator,
    EEGTextDataset,
    RunningStats,
    SplitPlanner,
    build_cache,
    clean_text,
    extract_sentence,
    mask_padding,
    normalize_features,
    pad_words,
    sentence_key,
)


def raw_words(sentence):
    """Build (words, bands, channels, measures) with explicit loops, independent of the package."""
    words = np.zeros((len(sentence["word"]), len(BANDS), NUM_CHANNELS, len(MEASURES)))
    for w, word in enumerate(sentence["word"]):
        for b, band in enumerate(BANDS):
            for m, measure in enumerate(MEASURES):
                words[w, b, :, m] = word["word_level_EEG"][measure][measure + band]
    return words


def subset_texts(cache_dir):
    return {name: {s["text"] for s in EEGTextDataset(cache_dir, name).samples} for name in SUBSETS}


# --- sample extraction ---------------------------------------------------------------------


def test_extraction_shape_and_layout():
    rng = np.random.default_rng(1)
    sentence = make_sentence(rng, "five words in this sentence")
    sample = extract_sentence(sentence, MEASURES, BANDS)
    assert sample["text"] == "five words in this sentence"
    assert sample["features"].shape == (5, 8, 105, 3)
    assert sample["features"].dtype == np.float32
    # Axis 1 is the frequency band and axis 3 the eye-tracking measure.
    np.testing.assert_allclose(sample["features"][:, 2, :, 1], as_array(sentence, 1, 2), rtol=1e-6)
    np.testing.assert_allclose(sample["features"][:, 7, :, 0], as_array(sentence, 0, 7), rtol=1e-6)


def test_padding_and_mask():
    rng = np.random.default_rng(2)
    sample = extract_sentence(make_sentence(rng, "only three words"), MEASURES, BANDS)
    features, mask = pad_words(torch.from_numpy(sample["features"]), max_words=50)
    assert features.shape == (50, 8, 105, 3)
    assert mask.tolist() == [1, 1, 1] + [0] * 47
    assert torch.equal(features[:3], torch.from_numpy(sample["features"]))
    assert torch.count_nonzero(features[3:]) == 0
    with pytest.raises(ValueError):
        pad_words(torch.zeros(4, 8, 105, 3), max_words=3)


def _without_word_eeg(sentence):
    del sentence["word"][1]["word_level_EEG"]


def _without_one_band(sentence):
    del sentence["word"][0]["word_level_EEG"]["TRT"]["TRT_a2"]


def _with_wrong_shape(sentence):
    sentence["word"][2]["word_level_EEG"]["GD"]["GD_g1"] = np.zeros(104)


def _with_scalar_nan(sentence):
    sentence["word"][2]["word_level_EEG"]["FFD"]["FFD_t1"] = np.float64("nan")


def _with_nan_value(sentence):
    sentence["word"][0]["word_level_EEG"]["FFD"]["FFD_b1"][17] = np.nan


def _with_nan_sentence_level(sentence):
    sentence["sentence_level_EEG"]["mean_a1"][3] = np.nan


def _without_sentence_level(sentence):
    del sentence["sentence_level_EEG"]


@pytest.mark.parametrize(
    "damage",
    [
        _without_word_eeg,
        _without_one_band,
        _with_wrong_shape,
        _with_scalar_nan,
        _with_nan_value,
        _with_nan_sentence_level,
        _without_sentence_level,
    ],
)
def test_sentences_with_missing_or_invalid_eeg_are_skipped(damage):
    rng = np.random.default_rng(3)
    sentence = make_sentence(rng, "a sentence with some words")
    assert extract_sentence(sentence, MEASURES, BANDS) is not None
    damage(sentence)
    assert extract_sentence(sentence, MEASURES, BANDS) is None


def test_sentences_without_recording_or_with_bad_length_are_skipped():
    rng = np.random.default_rng(4)
    assert extract_sentence(None, MEASURES, BANDS) is None
    assert extract_sentence(make_sentence(rng, "single"), MEASURES, BANDS) is None
    long_sentence = make_sentence(rng, "one two three four")
    assert extract_sentence(long_sentence, MEASURES, BANDS, max_words=3) is None
    assert extract_sentence(long_sentence, MEASURES, BANDS, max_words=4) is not None


def test_known_typos_are_fixed_in_the_target_text():
    rng = np.random.default_rng(5)
    sentence = make_sentence(rng, "an emp11111ty film.1")
    assert extract_sentence(sentence, MEASURES, BANDS)["text"] == "an empty film."
    assert clean_text("nothing to fix") == "nothing to fix"
    assert sentence_key("  The  CAT ") == sentence_key("the cat")


# --- split ---------------------------------------------------------------------------------


def test_split_planner_proportions():
    planner = SplitPlanner("dedup")
    planner.start_task(TASK_A, len(TASK_A))
    subsets = [planner.subset(i, text) for i, text in enumerate(TASK_A)]
    assert subsets == ["train"] * 8 + ["dev", "test"]
    with pytest.raises(ValueError):
        SplitPlanner("random")


def test_dedup_split_has_no_sentence_in_two_subsets(config):
    report = build_cache(config)
    assert report["split"] == "dedup"
    assert set(report["overlap"].values()) == {0}
    texts = subset_texts(config["data"]["cache_dir"])
    keys = {name: {sentence_key(text) for text in texts[name]} for name in SUBSETS}
    assert not keys["train"] & keys["dev"]
    assert not keys["train"] & keys["test"]
    assert not keys["dev"] & keys["test"]
    # Every sentence of both tasks is used, and all subsets are populated.
    assert keys["train"] | keys["dev"] | keys["test"] == {sentence_key(t) for t in TASK_A + TASK_B}
    assert all(keys[name] for name in SUBSETS)
    # The repeated sentences keep the subset they got in task A.
    assert sentence_key(TASK_A[9]) in keys["test"]
    assert sentence_key(TASK_A[0]) in keys["train"]
    assert sentence_key(TASK_A[1]) in keys["train"]


def test_dedup_split_keeps_all_recordings_of_a_sentence_together(config):
    build_cache(config)
    seen = {}
    for name in SUBSETS:
        for sample in EEGTextDataset(config["data"]["cache_dir"], name).samples:
            assert seen.setdefault(sentence_key(sample["text"]), name) == name
    test_samples = EEGTextDataset(config["data"]["cache_dir"], "test").samples
    # A9 is read by 3 subjects in task A and again by 3 subjects in task B.
    assert sum(sentence_key(s["text"]) == sentence_key(TASK_A[9]) for s in test_samples) == 6


def test_index_split_reproduces_the_notebooks_and_leaks_repeated_sentences(config):
    report = build_cache(config, split="index")
    assert report["split"] == "index"
    # 20 sentence positions x 3 subjects, 80/10/10 per task file.
    assert [report["subsets"][name]["samples"] for name in SUBSETS] == [48, 6, 6]
    # A9 and A1 are test sentences that are also training sentences; A0 is in dev and train.
    assert report["overlap"]["test_sentences_also_in_train"] == 2
    assert report["overlap"]["dev_sentences_also_in_train"] == 1


def test_report_only_writes_nothing(config, tmp_path):
    report = build_cache(config, report_only=True)
    assert sum(report["subsets"][name]["samples"] for name in SUBSETS) == 60
    assert not (tmp_path / "cache").exists()


def test_invalid_sentences_are_left_out_of_the_cache(tmp_path, corpus):
    _, tasks = corpus
    task = copy.deepcopy(tasks[0])
    del task["S1"][0]["word"][1]["word_level_EEG"]
    task["S2"][3] = None
    path = write_task(tmp_path / "damaged-dataset.pickle", task)
    config = make_config(tmp_path, [path])
    report = build_cache(config)
    assert report["skipped_sentences"] == 2
    train = EEGTextDataset(config["data"]["cache_dir"], "train").samples
    assert sum(report["subsets"][name]["samples"] for name in SUBSETS) == 28
    assert ("S1", 0) not in {(s["subject"], s["sentence_index"]) for s in train}
    assert ("S2", 3) not in {(s["subject"], s["sentence_index"]) for s in train}


def test_missing_files_give_clear_errors(tmp_path):
    config = make_config(tmp_path, [tmp_path / "absent.pickle"])
    with pytest.raises(FileNotFoundError, match="absent.pickle"):
        build_cache(config)
    with pytest.raises(FileNotFoundError, match="eeg2text.data"):
        EEGTextDataset(tmp_path / "no-cache", "train")


# --- normalisation -------------------------------------------------------------------------


def test_running_stats_match_numpy():
    rng = np.random.default_rng(6)
    words = rng.normal(loc=2.0, scale=3.0, size=(40, 8, 5, 3))
    stats = RunningStats(words.shape[1:])
    stats.update(words[:15])
    stats.update(words[15:])
    mean, std = stats.mean_std()
    np.testing.assert_allclose(mean, words.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(std, words.std(axis=0, ddof=1), rtol=1e-5)


def test_normalisation_is_applied_with_training_statistics_only(tmp_path):
    # Dev and test sentences are shifted by +100. If their words entered the statistics, the
    # mean would be near 20 instead of near 0.
    rng = np.random.default_rng(7)
    offsets = [0.0] * 8 + [100.0, 100.0]
    task = make_task(rng, TASK_A, num_channels=NUM_CHANNELS, offsets=offsets)
    config = make_config(tmp_path, [write_task(tmp_path / "taskA-dataset.pickle", task)])
    build_cache(config)
    cache_dir = config["data"]["cache_dir"]
    eps = config["data"]["norm_eps"]

    train = EEGTextDataset(cache_dir, "train", eps=eps)
    train_words = np.concatenate(
        [raw_words(task[s["subject"]][s["sentence_index"]]) for s in train.samples]
    )
    mean = train_words.mean(axis=0)
    std = train_words.std(axis=0, ddof=1)
    np.testing.assert_allclose(train.mean.numpy(), mean, atol=1e-4)
    np.testing.assert_allclose(train.std.numpy(), std, rtol=1e-4)
    assert abs(float(train.mean.mean())) < 0.5

    for name in SUBSETS:
        dataset = EEGTextDataset(cache_dir, name, eps=eps)
        for index, sample in enumerate(dataset.samples):
            item = dataset[index]
            raw = raw_words(task[sample["subject"]][sample["sentence_index"]])
            expected = (raw - mean) / (std + eps)
            n = sample["num_words"]
            np.testing.assert_allclose(item["features"][:n].numpy(), expected, rtol=1e-3, atol=1e-3)
            # The stored values are not the raw ones, and padding stays exactly zero.
            assert not np.allclose(item["features"][:n].numpy(), raw, atol=1e-2)
            assert torch.count_nonzero(item["features"][n:]) == 0
            assert item["mask"].tolist() == [1] * n + [0] * (dataset.max_words - n)

    # Training words are standardised; the shifted test words are far from zero.
    stacked = torch.cat(
        [train[i]["features"][: s["num_words"]] for i, s in enumerate(train.samples)]
    )
    assert abs(float(stacked.mean())) < 1e-3
    assert float(stacked.std()) == pytest.approx(1.0, abs=0.05)
    test_item = EEGTextDataset(cache_dir, "test", eps=eps)[0]
    assert float(test_item["features"][:4].mean()) > 50


def test_normalisation_can_be_switched_off(config, corpus):
    _, tasks = corpus
    build_cache(config)
    dataset = EEGTextDataset(config["data"]["cache_dir"], "train", normalize=False)
    sample = dataset.samples[0]
    raw = raw_words(tasks[0][sample["subject"]][sample["sentence_index"]])
    np.testing.assert_allclose(
        dataset[0]["features"][: sample["num_words"]].numpy(), raw, rtol=1e-5
    )


def test_constant_features_do_not_divide_by_zero(tmp_path):
    rng = np.random.default_rng(8)
    task = make_task(rng, TASK_A, num_channels=NUM_CHANNELS)
    for sentences in task.values():
        for sentence in sentences:
            for word in sentence["word"]:
                word["word_level_EEG"]["FFD"]["FFD_t1"][0] = 0.1
                word["word_level_EEG"]["GD"]["GD_g2"][:] = 0.0
    config = make_config(tmp_path, [write_task(tmp_path / "constant-dataset.pickle", task)])
    build_cache(config)
    for name in SUBSETS:
        dataset = EEGTextDataset(config["data"]["cache_dir"], name)
        assert float(dataset.std[0, 0, 0]) == pytest.approx(0.0, abs=1e-6)
        for index in range(len(dataset)):
            features = dataset[index]["features"]
            assert torch.isfinite(features).all()
            assert features[:, 0, 0, 0].abs().max() < 1e-3
            assert features[:, 7, :, 2].abs().max() < 1e-3
    constant = torch.full((4, 2), 3.0)
    assert torch.equal(normalize_features(constant, constant[0], torch.zeros(2)), torch.zeros(4, 2))


def test_dataset_reopens_its_memory_map_after_pickling(config):
    build_cache(config)
    dataset = EEGTextDataset(config["data"]["cache_dir"], "train")
    first = dataset[0]["features"]
    clone = pickle.loads(pickle.dumps(dataset))
    assert clone._words is None
    assert torch.equal(clone[0]["features"], first)


# --- labels --------------------------------------------------------------------------------


def test_mask_padding_sets_only_padded_positions_to_minus_100():
    input_ids = torch.tensor([[5, 6, 7, 1], [8, 1, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    labels = mask_padding(input_ids, attention_mask)
    assert labels.tolist() == [[5, 6, 7, 1], [8, 1, -100, -100]]
    assert input_ids[1, 2] == 0


def test_collator_pads_labels_with_minus_100(config, tokenizer):
    build_cache(config)
    dataset = EEGTextDataset(config["data"]["cache_dir"], "train")
    by_length = sorted(range(len(dataset)), key=lambda i: len(dataset.samples[i]["text"].split()))
    items = [dataset[by_length[0]], dataset[by_length[-1]]]
    batch = Collator(tokenizer, max_target_tokens=8)(items)

    assert batch["features"].shape == (2, 6, len(BANDS), NUM_CHANNELS, len(MEASURES))
    assert batch["mask"].shape == (2, 6)
    assert batch["texts"] == [item["text"] for item in items]
    encoded = tokenizer(batch["texts"], max_length=8)
    padded = encoded["attention_mask"] == 0
    assert padded.any()
    assert (batch["labels"][padded] == -100).all()
    assert torch.equal(batch["labels"][~padded], encoded["input_ids"][~padded])
    # No pad token id is left for the loss to learn from.
    assert tokenizer.pad_token_id not in batch["labels"].tolist()[0]
    assert tokenizer.pad_token_id not in batch["labels"].tolist()[1]


def test_collator_truncates_long_targets(config, tokenizer):
    build_cache(config)
    dataset = EEGTextDataset(config["data"]["cache_dir"], "train")
    batch = Collator(tokenizer, max_target_tokens=3)([dataset[0], dataset[1]])
    assert batch["labels"].shape[1] == 3

"""BLEU and ROUGE checked against values worked out by hand in the comments."""

import math

import pytest

from eeg2text.metrics import (
    corpus_bleu,
    lcs_length,
    rouge_l,
    rouge_n,
    score_texts,
    tokenize,
)


def words(text):
    """Whitespace tokens of a test sentence."""
    return text.split()


REFERENCE = words("the cat is on the mat")
HYPOTHESIS = words("the cat sat on the mat")


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("The cat, the Mat!") == ["the", "cat", "the", "mat"]


def test_identical_sentences_score_one():
    sentence = words("a quick brown fox jumps")
    for n in range(1, 5):
        assert corpus_bleu([sentence], [sentence], max_n=n) == pytest.approx(1.0)
    assert rouge_n(sentence, sentence, 1) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert rouge_n(sentence, sentence, 2) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert rouge_l(sentence, sentence) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_bleu_partial_overlap():
    # Hypothesis: the cat sat on the mat (6 words). Reference: the cat is on the mat (6 words).
    # Unigrams: the(2) cat on mat match, "sat" does not          -> p1 = 5/6
    # Bigrams:  "the cat", "on the", "the mat" match out of 5    -> p2 = 3/5
    # Trigrams: only "on the mat" matches out of 4               -> p3 = 1/4
    # 4-grams:  none of the 3 match                              -> p4 = 0
    # Lengths are equal, so the brevity penalty is 1.
    # BLEU-1 = 5/6
    # BLEU-2 = sqrt(5/6 * 3/5) = sqrt(1/2)
    # BLEU-3 = (5/6 * 3/5 * 1/4) ** (1/3) = (1/8) ** (1/3) = 1/2
    # BLEU-4 = 0 because p4 = 0 and there is no smoothing
    assert corpus_bleu([REFERENCE], [HYPOTHESIS], max_n=1) == pytest.approx(5 / 6)
    assert corpus_bleu([REFERENCE], [HYPOTHESIS], max_n=2) == pytest.approx(math.sqrt(0.5))
    assert corpus_bleu([REFERENCE], [HYPOTHESIS], max_n=3) == pytest.approx(0.5)
    assert corpus_bleu([REFERENCE], [HYPOTHESIS], max_n=4) == 0.0


def test_bleu_brevity_penalty():
    # Hypothesis "the cat" (2 words) against a 6-word reference: p1 = 2/2, p2 = 1/1.
    # Brevity penalty = exp(1 - 6/2) = exp(-2) = 0.135335...
    hypothesis = words("the cat")
    reference = words("the cat sat on the mat")
    assert corpus_bleu([reference], [hypothesis], max_n=1) == pytest.approx(math.exp(-2))
    assert corpus_bleu([reference], [hypothesis], max_n=2) == pytest.approx(math.exp(-2))


def test_bleu_clips_repeated_words():
    # "the" occurs once in the reference, so only 1 of the 4 hypothesis unigrams counts: 1/4.
    # The hypothesis is longer than the reference, so there is no brevity penalty.
    assert corpus_bleu([words("the cat")], [words("the the the the")], max_n=1) == 0.25


def test_bleu_is_pooled_over_the_corpus():
    # Sentence 1: "a b" vs "a b"          -> 2 of 2 unigrams match
    # Sentence 2: "c d e f" vs "c x e y"  -> 2 of 4 unigrams match
    # Corpus BLEU-1 = (2 + 2) / (2 + 4) = 2/3, not the mean of 1.0 and 0.5.
    references = [words("a b"), words("c x e y")]
    hypotheses = [words("a b"), words("c d e f")]
    assert corpus_bleu(references, hypotheses, max_n=1) == pytest.approx(2 / 3)


def test_bleu_empty_hypothesis_is_zero():
    assert corpus_bleu([REFERENCE], [[]], max_n=1) == 0.0


def test_rouge_partial_overlap():
    # Same pair as the BLEU test, both 6 words long.
    # ROUGE-1: 5 shared unigrams      -> P = R = F1 = 5/6
    # ROUGE-2: 3 shared bigrams of 5  -> P = R = F1 = 3/5
    # ROUGE-L: longest common subsequence "the cat on the mat" = 5 -> P = R = F1 = 5/6
    for key in ("precision", "recall", "f1"):
        assert rouge_n(REFERENCE, HYPOTHESIS, 1)[key] == pytest.approx(5 / 6)
        assert rouge_n(REFERENCE, HYPOTHESIS, 2)[key] == pytest.approx(3 / 5)
        assert rouge_l(REFERENCE, HYPOTHESIS)[key] == pytest.approx(5 / 6)


def test_rouge_precision_and_recall_differ_for_a_short_hypothesis():
    # Hypothesis "the cat sat" (3 words) against "the cat sat on the mat" (6 words).
    # ROUGE-1: 3 shared -> P = 3/3 = 1, R = 3/6 = 0.5, F1 = 2 * 1 * 0.5 / 1.5 = 2/3
    # ROUGE-2: 2 shared bigrams -> P = 2/2 = 1, R = 2/5 = 0.4, F1 = 0.8 / 1.4 = 4/7
    # ROUGE-L: LCS = 3 -> same as ROUGE-1
    reference = words("the cat sat on the mat")
    hypothesis = words("the cat sat")
    rouge1 = rouge_n(reference, hypothesis, 1)
    assert rouge1["precision"] == pytest.approx(1.0)
    assert rouge1["recall"] == pytest.approx(0.5)
    assert rouge1["f1"] == pytest.approx(2 / 3)
    rouge2 = rouge_n(reference, hypothesis, 2)
    assert rouge2["precision"] == pytest.approx(1.0)
    assert rouge2["recall"] == pytest.approx(0.4)
    assert rouge2["f1"] == pytest.approx(4 / 7)
    assert rouge_l(reference, hypothesis)["f1"] == pytest.approx(2 / 3)


def test_rouge_l_respects_word_order():
    # "b a c" against "a b c": every word is shared (ROUGE-1 = 1), but the longest common
    # subsequence has 2 words ("a c" or "b c"), so ROUGE-L = 2/3.
    reference = words("a b c")
    hypothesis = words("b a c")
    assert lcs_length(reference, hypothesis) == 2
    assert rouge_n(reference, hypothesis, 1)["f1"] == pytest.approx(1.0)
    assert rouge_l(reference, hypothesis)["f1"] == pytest.approx(2 / 3)


def test_rouge_no_overlap_is_zero():
    assert rouge_n(["a"], ["b"], 1) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert rouge_l(["a"], []) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_score_texts_combines_metrics_at_word_level():
    scores = score_texts(["The cat is on the mat."], ["the cat sat on the mat"])
    assert scores["bleu1"] == pytest.approx(5 / 6)
    assert scores["bleu2"] == pytest.approx(math.sqrt(0.5))
    assert scores["bleu3"] == pytest.approx(0.5)
    assert scores["bleu4"] == 0.0
    assert scores["rouge1"]["f1"] == pytest.approx(5 / 6)
    assert scores["rouge2"]["recall"] == pytest.approx(3 / 5)
    assert scores["rougeL"]["precision"] == pytest.approx(5 / 6)
    assert scores["num_sentences"] == 1


def test_score_texts_averages_rouge_over_sentences():
    # ROUGE-1 F1 is 1.0 for the first pair and 0.0 for the second, so the mean is 0.5.
    scores = score_texts(["a b", "c d"], ["a b", "e f"])
    assert scores["rouge1"]["f1"] == pytest.approx(0.5)


def test_score_texts_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError):
        score_texts(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        score_texts([], [])

"""Word-level BLEU and ROUGE in plain Python.

The definitions are written out here so that they are explicit and can be checked against
hand-computed examples in the tests without nltk or rouge_score:

- BLEU is corpus-level with one reference per hypothesis: clipped n-gram matches and n-gram totals
  are summed over all sentences before the precisions are taken, the weights are uniform, the
  brevity penalty uses the total lengths, and there is no smoothing (a zero precision gives 0).
- ROUGE-N and ROUGE-L are computed per sentence and averaged over sentences.

Both work on lower-cased word tokens with punctuation removed. There is no stemming.
"""

import math
import re
from collections import Counter

_WORD = re.compile(r"\w+")


def tokenize(text):
    """Split text into lower-cased word tokens, dropping punctuation."""
    return _WORD.findall(text.lower())


def ngrams(tokens, n):
    """Count the n-grams of a token list."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(references, hypotheses, max_n=4):
    """Corpus BLEU with uniform weights over 1..max_n-grams, in the range 0 to 1.

    `references` and `hypotheses` are lists of token lists of the same length.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same number of sentences")
    matches = [0] * max_n
    totals = [0] * max_n
    reference_length = 0
    hypothesis_length = 0
    for reference, hypothesis in zip(references, hypotheses):
        reference_length += len(reference)
        hypothesis_length += len(hypothesis)
        for n in range(1, max_n + 1):
            hypothesis_counts = ngrams(hypothesis, n)
            reference_counts = ngrams(reference, n)
            # Clipping: an n-gram is credited at most as often as it occurs in the reference.
            matches[n - 1] += sum((hypothesis_counts & reference_counts).values())
            totals[n - 1] += sum(hypothesis_counts.values())
    if hypothesis_length == 0 or min(matches) == 0:
        return 0.0
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals)) / max_n
    if hypothesis_length > reference_length:
        brevity_penalty = 1.0
    else:
        brevity_penalty = math.exp(1.0 - reference_length / hypothesis_length)
    return brevity_penalty * math.exp(log_precision)


def _precision_recall_f1(overlap, hypothesis_total, reference_total):
    precision = overlap / hypothesis_total if hypothesis_total else 0.0
    recall = overlap / reference_total if reference_total else 0.0
    if precision + recall == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_n(reference, hypothesis, n):
    """ROUGE-N precision, recall and F1 for one pair of token lists."""
    reference_counts = ngrams(reference, n)
    hypothesis_counts = ngrams(hypothesis, n)
    overlap = sum((reference_counts & hypothesis_counts).values())
    return _precision_recall_f1(
        overlap, sum(hypothesis_counts.values()), sum(reference_counts.values())
    )


def lcs_length(a, b):
    """Length of the longest common subsequence of two token lists."""
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, 1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(reference, hypothesis):
    """ROUGE-L precision, recall and F1 for one pair of token lists."""
    return _precision_recall_f1(lcs_length(reference, hypothesis), len(hypothesis), len(reference))


def score_texts(reference_texts, hypothesis_texts):
    """Score generated sentences against reference sentences.

    Returns BLEU-1 to BLEU-4 (corpus level) and ROUGE-1, ROUGE-2 and ROUGE-L precision, recall
    and F1 (mean over sentences), all in the range 0 to 1.
    """
    if len(reference_texts) != len(hypothesis_texts):
        raise ValueError("reference and hypothesis lists must have the same length")
    if not reference_texts:
        raise ValueError("no sentences to score")
    references = [tokenize(text) for text in reference_texts]
    hypotheses = [tokenize(text) for text in hypothesis_texts]

    scores = {f"bleu{n}": corpus_bleu(references, hypotheses, max_n=n) for n in range(1, 5)}
    per_sentence = {
        "rouge1": [rouge_n(r, h, 1) for r, h in zip(references, hypotheses)],
        "rouge2": [rouge_n(r, h, 2) for r, h in zip(references, hypotheses)],
        "rougeL": [rouge_l(r, h) for r, h in zip(references, hypotheses)],
    }
    for name, values in per_sentence.items():
        scores[name] = {
            key: sum(value[key] for value in values) / len(values)
            for key in ("precision", "recall", "f1")
        }
    scores["num_sentences"] = len(references)
    return scores

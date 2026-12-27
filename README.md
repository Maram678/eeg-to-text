# EEG-to-Text Decoding on ZuCo

A CNN and Transformer encoder turns word-level EEG features, recorded while people read sentences (the ZuCo dataset), into input embeddings for a pretrained BART or T5 model that generates the sentence. This repository is one team member's cleaned-up and corrected version of the notebooks of a university team graduation project; it reports no scores, because none were recorded and the notebooks' evaluation used teacher forcing (see [Results](#results)).

## Problem

Open-vocabulary EEG-to-text decoding asks whether the sentence a person is reading can be reconstructed from non-invasive brain recordings. EEG is noisy, recordings differ between people, and the available datasets are small, so it is easy to build a pipeline whose output looks fluent only because a large language model is doing the writing. This repository contains the team's pipeline and an evaluation that separates what comes from the EEG signal from what comes from the language model.

## Where it is useful

- As a starting point for experiments on ZuCo with a pretrained sequence-to-sequence model, with the data handling and evaluation pitfalls of this task already addressed.
- As a worked example of how teacher forcing, sentence overlap between subsets and unapplied normalisation can make results in this area look better than they are.

It is a research and learning project, not a usable brain-computer interface.

## Key features

- The team's architecture as an installable package: one small CNN per word position, adapters, a Transformer encoder, and a projection into the language model's embedding space.
- Language model chosen in the configuration: `t5-large` (default), `facebook/bart-base` or `facebook/bart-large`, each with the hyperparameters of the notebook that used it.
- A split in which every sentence text is in exactly one of train, dev and test, with the notebooks' original split available as an option and a report of the overlap it causes.
- Normalisation statistics computed on the training subset only and applied when samples are read.
- Evaluation by free-running beam-search generation on the test subset, with word-level BLEU-1 to BLEU-4 and ROUGE-1/2/L. The notebooks' teacher-forced protocol is available behind an explicit flag and its output is labelled as not comparable.
- A noise-input baseline (`--noise-baseline`) that replaces the EEG features with Gaussian noise.
- BLEU and ROUGE written in plain Python and tested against hand-computed examples.
- CPU tests on synthetic data with a small stand-in for the language model, so nothing is downloaded.

## How it works

```mermaid
flowchart LR
    A["Word-level EEG<br/>up to 50 words x 8 bands<br/>x 105 channels x 3 measures"] --> B["50 CNNs<br/>one per word position"]
    B --> C["50 adapters<br/>Linear, GELU, LayerNorm"]
    C --> D["Sinusoidal positions<br/>LayerNorm"]
    D --> E["Transformer encoder<br/>4 layers, 8 heads"]
    E --> F["Projection to the<br/>LM hidden size"]
    F --> G["BART or T5<br/>via inputs_embeds"]
    G --> H["Generated sentence"]
```

For every word a reader fixated, ZuCo provides EEG band power in 8 frequency bands (two each of theta, alpha, beta and gamma) over 105 channels, for three eye-tracking measures: first fixation duration (FFD), total reading time (TRT) and gaze duration (GD). A word is therefore an 8 x 105 grid with 3 channels, which a 2-layer CNN reduces to a vector. Sentences are zero-padded to 50 words, and padded positions are masked in the Transformer encoder and in the language model. The encoder output takes the place of the language model's token embeddings; during training the language model receives the target sentence as labels.

| Setting | `default.yaml` | `bart_base.yaml` | `bart_large.yaml` |
|---|---|---|---|
| Notebook it follows | BrainSignals_into_Txt | cnn full model | test bart model 2 |
| Language model | `t5-large`, frozen | `facebook/bart-base`, frozen | `facebook/bart-large`, fine-tuned at 1e-5 |
| CNN (kernel 5, BatchNorm, ReLU) | 3 -> 16 -> 32 channels | 3 -> 10 -> 15 | 3 -> 10 -> 15 |
| CNN output / Transformer width | 64 / 1024 | 32 / 768 | 64 / 512 |
| Projection | 1024 -> 1024 | none | 512 -> 1024 |
| Encoder parameters | 124.8M | 43.8M | 55.4M |
| Encoder learning rate / epochs | 2e-4 / 20 | 2e-4 / 25 | 1e-4 / 20 |

Common to all three: Transformer encoder with 4 layers, 8 heads and dropout 0.2; AdamW; StepLR halving the learning rates every 5 epochs; gradient clipping at norm 1.0; batch size 32; beam search with 20 beams and a maximum length of 50 tokens. The default configuration is the one from the most complete notebook, which used T5-large.

## Dataset

ZuCo is a corpus of simultaneous EEG and eye-tracking recordings of people reading English sentences: ZuCo 1.0 (Hollenstein et al., 2018) and ZuCo 2.0 (Hollenstein et al., 2020). The team used four reading tasks: sentiment reading (SR), normal reading (NR) and task-specific reading (TSR) from ZuCo 1.0, and normal reading from ZuCo 2.0. The number of sentences and samples the team trained on is not recorded in the notebooks.

Measured with this repository's extraction on the team's pickles (all four tasks, the ZuCo 2.0 file in its two parts; `results/data/split_dedup.json`): 17,555 sentence recordings are usable and 2,359 are skipped (missing or invalid EEG, or more than 50 words). One sample is one subject reading one sentence.

| Subset | Samples | Words with EEG | Distinct sentences |
|---|---|---|---|
| train | 14,386 | 172,545 | 1,020 |
| dev | 1,551 | 17,910 | 119 |
| test | 1,618 | 17,828 | 123 |

No sentence text is in two subsets. The notebooks' original split (`--split index`, `results/data/split_index_report_only.json`) puts 49 of its 146 distinct test sentences and 27 of its 169 dev sentences also in the training subset, and 34 test sentences also in dev.

The data is not included. Download the ZuCo Matlab files from the Open Science Framework pages of the two datasets and check their terms of use. This code does not read the Matlab files directly. It reads the per-task pickle files produced by the preprocessing scripts of the EEG-To-Text repository by Zhenhailong Wang and Heng Ji (`MikeWangWZHL/EEG-To-Text` on GitHub, `scripts/prepare_dataset.sh`). Each pickle is a dictionary that maps a subject to a list of sentence records with the sentence text, the fixated words with their `word_level_EEG` features, and `sentence_level_EEG`.

Place the pickles as below, or list their paths under `data.task_files` in the configuration:

```
data/zuco/
├── task1-SR/task1-SR-dataset.pickle
├── task2-NR/task2-NR-dataset.pickle
├── task3-TSR/task3-TSR-dataset.pickle
└── task2-NR-2.0/task2-NR-2.0-dataset.pickle
```

The team's notebooks read these pickles from Kaggle datasets uploaded by a teammate, with the ZuCo 2.0 file stored in two parts. Any number of task files can be listed.

## Results

**No results are recorded.** None of the five source notebooks has a stored metric, a results cell or a training log, and no run logs could be retrieved, so there is no number that can be quoted here.

Any scores that were obtained with the notebooks' evaluation code would not be valid evidence of decoding either. Two of the three evaluation notebooks computed predictions as the argmax of a forward pass that was given the target sentence. This is teacher forcing: at every step the decoder receives the correct previous words, and only has to predict the next one. Scores obtained this way are not comparable with scores from free generation, where the model has to produce the whole sentence from the EEG features alone. This is a known problem in EEG-to-text work. Jo et al. ("Are EEG-to-Text Models Working?", arXiv:2405.06459) showed that teacher-forced scores of this kind can be matched by models that receive noise instead of EEG, and the repository this project builds on now points to that paper.

The corrected code in this repository has not been trained or evaluated on the real ZuCo data. It has only been run on synthetic data in the tests. To produce valid numbers:

```bash
python -m eeg2text.data --config configs/default.yaml       # build the cache, print the split report
python -m eeg2text.train --config configs/default.yaml      # writes outputs/best.pt
python -m eeg2text.evaluate --checkpoint outputs/best.pt    # free generation, test subset
python -m eeg2text.evaluate --checkpoint outputs/best.pt --noise-baseline
```

The first evaluation command gives the scores to report. The second gives the same model's scores when its input is noise; the EEG result only means something to the extent that it is higher. `--teacher-forcing` reproduces the notebooks' protocol for reference, and prints and stores its scores with the label `teacher_forced`.

## Getting started

Requires Python 3.10 or later. Training needs a GPU: T5-large or BART plus an encoder of 44M to 125M parameters.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# Build the feature cache once; it serves all three configurations
python -m eeg2text.data --config configs/default.yaml

# Only report subset sizes and sentence overlap for the notebooks' original split
python -m eeg2text.data --config configs/default.yaml --split index --report-only

# Train with T5-large (default), BART-base or BART-large
python -m eeg2text.train --config configs/default.yaml
python -m eeg2text.train --config configs/bart_base.yaml

# Evaluate the best checkpoint on the test subset
python -m eeg2text.evaluate --checkpoint outputs/best.pt
python -m eeg2text.evaluate --checkpoint outputs/bart_base/best.pt --num-beams 5

# Run the tests (synthetic data, no downloads)
pytest
```

Evaluation prints the metrics and a few generated sentences next to their references, and writes `metrics_*.json` and `predictions_*.jsonl` (every reference and prediction) beside the checkpoint. There is no separate prediction script, because the model's input is a preprocessed ZuCo sentence rather than something a user can supply directly.

## Project structure

```
eeg-to-text/
├── configs/
│   ├── default.yaml          # T5-large, all paths and hyperparameters
│   ├── bart_base.yaml        # overrides for BART-base
│   └── bart_large.yaml       # overrides for BART-large
├── src/eeg2text/
│   ├── data.py               # sample extraction, split, normalisation, cache, dataset, collator
│   ├── model.py              # per-word CNNs, adapters, Transformer encoder, LM wrapper, checkpoints
│   ├── train.py              # optimizer, training loop, best checkpoint by dev loss
│   ├── evaluate.py           # free generation, teacher-forced mode, noise baseline
│   ├── metrics.py            # word-level BLEU and ROUGE in plain Python
│   └── utils.py              # configuration, seeding
├── tests/                    # synthetic ZuCo-style data and a stand-in language model
└── notebooks/eeg_to_text.ipynb   # cleaned end-to-end notebook, no outputs
```

## Changes from the original notebooks

The architecture, the hyperparameters and the overall approach are the team's. The changes below fix bugs and methodology problems found while cleaning up.

Data

- **Normalisation is now applied.** The notebooks computed z-score statistics and then assigned the result into the temporary dictionary that the dataset returns for each item, so the stored samples were never changed and the caches were written from unnormalised features. Statistics are still computed over the words of the training subset only, as the notebooks intended, and are applied when a sample is read.
- **Epsilon on the standard deviation**, so features that are constant in the training data do not divide by zero.
- **No sentence text in two subsets.** The notebooks split each task file 80/10/10 by sentence position. A sentence that occurs in more than one task file can then be in the training and the test subset. The default split applies the same proportions to the sentences not seen in an earlier task file and keeps repeated sentences where they first appeared. The original split is available as `split: index`, and the data command reports the overlap of either split. On the real data the original split has 49 test sentences that are also training sentences (see [Dataset](#dataset)).
- **Known typos in two ZuCo sentences are fixed before the target is tokenised.** In the notebooks the fix ran after tokenisation and had no effect.
- **A memory-mapped cache replaces LMDB.** The notebooks pickled every padded sample, including target token ids, into LMDB. Here the un-padded word features are written to one raw float32 file per subset and read through a memory map. This needs no extra dependency, could be tested, takes less disk space, and keeps tokenisation out of the cache so that one cache serves T5 and BART.
- Sentence-level EEG is no longer stored. It was extracted and normalised but never used by the model. Sentences whose sentence-level EEG is missing or NaN are still skipped, as before.

Model

- **The projection is sized from the language model.** It was hard-coded to 1024. With `projection: false` the Transformer width must equal the language model's hidden size, as in the BART-base notebook.
- The model has a `generate` method. Only one notebook had one; the others repeated the encoder's forward pass inside their evaluation functions.

Training

- **Every trainable parameter is in the optimizer.** The notebooks listed the CNNs, adapters and Transformer encoder but left out the projection and a LayerNorm, which therefore stayed at their random initial values. A frozen language model is no longer passed to the optimizer.
- **Padding positions in the labels are set to -100.** The notebooks left pad token ids in the labels, so the loss also rewarded predicting pad tokens at padded positions.
- **The scheduler is stepped once per epoch without an argument.** The T5 notebook called `scheduler.step(dev_loss)`, which StepLR reads as an epoch number.
- **The best checkpoint is the one with the lowest dev loss.** The BART-base notebook saved on every epoch except each sixth because of an inverted condition, and did not track the best one. A frozen language model is not stored in the checkpoint.
- Random seeds are set, and the configuration and normalisation statistics are saved with the checkpoint.

Evaluation

- **Free-running generation with beam search is the reported protocol**, as explained under Results. Only the BART-base notebook generated freely.
- **Test subset only.** The BART-large notebook pooled the test and dev subsets.
- **BLEU is computed on words.** Two notebooks passed raw strings to the BLEU function, which then compares characters. The third used sub-word tokens, uneven weights for BLEU-3 and smoothing for BLEU-4 only. Here BLEU-1 to BLEU-4 are corpus-level with uniform weights and no smoothing.
- **ROUGE is always computed.** In the BART-base notebook the ROUGE lines were commented out, so it printed 0. ROUGE-2 is added. There is no stemming, unlike the `rouge_score` settings in the notebooks, so scores are slightly stricter.
- References are the original sentences rather than the decoded, truncated target ids.
- A noise-input baseline is added.

Found when running on the real data

- **The language model is cast to float32 after loading.** Recent versions of transformers (5.x) keep the precision stored with the checkpoint, which loaded `facebook/bart-large` in half precision next to the float32 encoder, and training stopped with a dtype error.
- **Training can resume** (`--resume`) from `resume.pt`, which holds the trainable weights and the optimizer and scheduler state after every epoch, so a run cut off by a time limit continues where it stopped. The file is removed when training finishes.
- Evaluation takes `--batch-size` (memory only; each sentence is decoded on its own) and stores the generation settings and the time taken with the scores.

Not carried over: the `cnn model bart large` notebook, which loads a BART-large checkpoint into a T5-small model and stops with an error; an unrelated toy translation loop in the data preparation notebook; and an earlier, commented-out version of the model.

## Limitations

- **No measured performance.** Nothing here shows that the model decodes text from EEG. Other groups have found that models of this kind often do no better with EEG than with noise.
- **The same people are in every subset.** The split is by sentence, so the test subset contains unseen sentences read by subjects whose other recordings were used for training.
- **Fifty separate CNNs.** Most of the encoder's parameters are in the per-position CNNs. Late positions see few real words, and their BatchNorm statistics are dominated by zero padding.
- **Only fixated words have features.** The preprocessing keeps a word only if the reader fixated it, so the EEG sequence can be shorter than the sentence and its positions do not map one-to-one to words.
- **Long targets are truncated** to 50 tokens for training, while references for scoring are the full sentences.
- **The noise baseline is test-time only.** It feeds noise to a model trained on EEG and keeps the attention mask, so the number of words is still visible. It does not show what a model trained on noise would score.
- The Kaggle datasets and checkpoints that the notebooks loaded are not part of this repository, and how those cached datasets were prepared could not be checked.

## Next steps

- Train the three configurations and record free-generation scores with the noise baseline beside them.
- Add a train-time noise baseline: train the same model on noise inputs and compare, as in Jo et al.
- Measure the sentence overlap of the original split on the real data (`--split index --report-only`).
- Evaluate on held-out subjects.
- Share one CNN across word positions and keep padding out of the BatchNorm statistics.

## Authorship and credits

This was a team graduation project at Helwan University, Faculty of Computers and Artificial Intelligence. This repository is one team member's cleaned-up and corrected version of the team's notebooks. The project work was shared by the whole team.

- The ZuCo data extraction and dataset code (`src/eeg2text/data.py`) are adapted from the EEG-To-Text repository by Zhenhailong Wang and Heng Ji, the code for "Open Vocabulary Electroencephalography-To-Text Decoding and Zero-shot Sentiment Classification" (AAAI 2022). The idea of feeding EEG features to a pretrained BART as input embeddings also comes from that work. The per-word CNN encoder is the team's.
- ZuCo is by Hollenstein et al.: "ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading" (Scientific Data, 2018) and "ZuCo 2.0: A Dataset of Physiological Recordings During Natural Reading and Annotation" (LREC 2020). Check the terms of the dataset and of the EEG-To-Text repository before reusing the data or the adapted code.
- The pretrained language models are BART (Lewis et al.) and T5 (Raffel et al.), loaded through Hugging Face Transformers.
- The sentiment classification part of the project is not included in this repository. None of the source notebooks contains it.

## Source

Refactored from five Kaggle notebooks:

- [BrainSignals_into_Txt](https://www.kaggle.com/code/maramkhalid67/brainsignals-into-txt): data preparation, model, training and evaluation with T5-large. Currently private.
- [all data preparing v2](https://www.kaggle.com/code/maramkhalid67/all-data-preparing-v2): data preparation.
- [cnn full model](https://www.kaggle.com/code/maramkhalid67/cnn-full-model): BART-base, with beam-search generation. Currently private.
- [test bart model 2](https://www.kaggle.com/code/maramkhalid67/test-bart-model-2): BART-large evaluation. Currently private.
- [cnn model bart large](https://www.kaggle.com/code/maramkhalid67/cnn-model-bart-large): an experiment that does not run; used only as evidence of the checkpoint it tried to load. Currently private.

## Licence

The code written for this repository is released under the [MIT License](LICENSE).

One exception: `src/eeg2text/data.py` is adapted from the EEG-To-Text repository by Zhenhailong Wang and Heng Ji, which is published without a licence file. The parts of that file taken from their code remain under their copyright and are not covered by the MIT License; ask the original authors before reusing them.

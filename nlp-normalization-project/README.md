# Corpus-Driven Text Normalization and Sentiment Analysis

This project studies whether correcting informal English before sentiment classification improves binary positive/negative predictions. It provides a reproducible synthetic experiment, a curated subset of GoEmotions Reddit comments, two model variants, interactive demos, result generation, plotting, and regression tests.

The pipeline first expands fixed shorthand and fixes obvious repeated-letter forms. It then optionally uses a spelling decoder trained on clean-to-noisy edit pairs. Finally, a TF-IDF/logistic-regression classifier predicts sentiment.

## Requirements

- Python 3.10 or newer
- NumPy

NumPy is the only Python dependency declared in `requirements.txt`. The project does not require an external API or an internet connection during execution.

Install NumPy from the project directory:

```powershell
py -m pip install -r requirements.txt
```

If `py` is unavailable, replace it with `python`.

## Quick start

Run the forum-adapted interactive demo:

```powershell
py run_project.py demo
```

Classify a single post:

```powershell
py run_project.py demo "Nah I dont think the update is good enough"
```

Use the review/template-trained system instead:

```powershell
py run_project.py demo --domain reviews "tbh this app is enjyoable rn!"
```

In interactive mode, enter each post at `Post>` and press Enter on an empty line to exit. The demo shows raw text, rule normalization, frequency-channel normalization, and neural-channel normalization with a sentiment label for each stage.

## Commands

Reproduce the corpus, evaluation, report, metrics, and prediction file:

```powershell
py run_project.py evaluate
```

Write a separate reproduction to a directory without overwriting the bundled output:

```powershell
py run_project.py evaluate --output reproduced
```

Run the runtime and traced-memory benchmark:

```powershell
py run_project.py benchmark
```

Choose the number of benchmark repetitions:

```powershell
py run_project.py benchmark --repeats 10
```

Run the test suite:

```powershell
py -m unittest -v
```

Generate the WER comparison plot from existing metrics:

```powershell
py plot_results.py
```

## Project structure

| File | Purpose |
|---|---|
| `run_project.py` | Command-line entry point for demo, evaluation, and benchmark modes |
| `corpus.py` | Builds the deterministic synthetic corpus and challenge set |
| `textops.py` | Tokenization and character-edit operations |
| `normalizer.py` | Fixed rules, learned forum expansions, frequency channel, and neural channel |
| `sentiment.py` | TF-IDF features and L2-regularized binary logistic regression |
| `benchmark.py` | Measures setup, normalization, pipeline runtime, CPU time, and traced memory |
| `plot_results.py` | Creates the WER comparison chart from `results/metrics.json` |
| `test_project.py` | Regression tests for data isolation and core pipeline behavior |
| `REPORT.md` | Detailed experiment report with methods, tables, and error analysis |
| `data/corpus.jsonl` | Complete generated/curated corpus records |
| `data/goemotions_sample.json` | Frozen GoEmotions-derived forum sample |
| `data/SOURCES.md` | Corpus provenance, splits, annotation, and licensing information |
| `results/metrics.json` | Development sweeps, metrics, confusion matrices, and forum adaptation results |
| `results/predictions.csv` | Predictions and normalized text for every held-out row |
| `results/performance.json` | Runtime, CPU, setup, and memory measurements |
| `results/wer.png` | WER comparison chart |

## Method

### Normalization

The normalizer supports five preprocessing modes:

1. `raw`: returns the original text.
2. `rules`: expands built-in shorthand, protects URLs and mentions, and collapses eligible repeated letters.
3. `frequency`: applies rules, then ranks candidate corrections using global edit-operation frequencies.
4. `neural`: applies rules, then ranks candidates using a learned one-hidden-layer neural edit model and corpus context.
5. `reference`: uses the project reference text; this is an upper-bound comparison.

The neural channel estimates probabilities for insertion, deletion, substitution, transposition, and unchanged operations from word features. Candidate scores combine edit likelihood with unigram and smoothed left/right context probabilities. A confidence margin prevents uncertain replacements.

In the forum-adapted system, shorthand expansions are learned from the forum training comments only when they have consistent support from at least two posts and do not conflict with an existing reference word or replacement.

### Sentiment

`SentimentClassifier` creates TF-IDF word and adjacent-bigram features, then fits L2-regularized logistic regression. Labels are binary: `positive` and `negative`.

Evaluation reports:

- Accuracy
- Macro F1
- Word error rate
- Exact match
- Accuracy change in percentage points
- Predictions corrected or lost relative to raw text
- Paired bootstrap confidence interval for the forum adaptation

## Data

| Dataset | Train | Development | Test | Purpose |
|---|---:|---:|---:|---|
| Synthetic review-style posts | 432 | 144 | 288 | Controlled noisy-to-clean normalization |
| Hand-written challenge posts | 0 | 0 | 24 | Negation and out-of-template stress test |
| Curated GoEmotions comments | 160 | 40 | 130 | Forum adaptation and real-text evaluation |

The synthetic corpus is reproducible with seed `47`. Sentence patterns, template variants, and clean/noisy spelling pairs are isolated across splits. The GoEmotions subset preserves source IDs and emotion labels while adding project polarity and normalization references.

The positive and negative split counts are balanced. More details and attribution are in `data/SOURCES.md`.

## Experiment design

The project distinguishes two evaluation protocols:

- **Fixed classifier:** fit on clean training references, then reuse it for raw and normalized test text. This isolates preprocessing at inference time.
- **Matched training:** fit one classifier for each preprocessing mode and evaluate it on text transformed by the same mode. This measures an end-to-end normalization pipeline.

For the real-comment experiment, the adapted system combines the synthetic training posts with 160 additional forum training comments. It then learns forum context and shorthand while the held-out 130-comment test split remains separate.

The bundled report includes the synthetic results, challenge-set results, transfer from the template domain, adapted-forum results, changed-prediction examples, and limitations. Open `REPORT.md` for the full tables.

## Key bundled results

On the 288-post synthetic test set, the neural normalizer:

- Reduced word error rate from 18.34% to 2.36%
- Reached 100.00% sentiment accuracy with the fixed clean-reference-trained classifier
- Reached 100.00% accuracy with matched preprocessing

On the 24-post challenge set, the fixed-classifier neural result was 79.17% accuracy, a 20.83 percentage-point improvement over raw text.

On 130 curated GoEmotions comments, a classifier trained on template text plus 160 real forum comments scored 80.00% on raw text. Applying the adapted neural normalizer changed accuracy to 77.69%, based on a held-out descriptive evaluation that is sensitive to sample selection.

These numbers describe the bundled datasets and are not a claim of universal performance. See `REPORT.md` for methodology and caveats.

## Reproducing and inspecting results

Evaluation creates or replaces these project files:

- `data/corpus.jsonl`
- `results/predictions.csv`
- `results/metrics.json`
- `REPORT.md`

Use `--output <directory>` to keep the original bundled results and create another reproduction. The benchmark writes `results/performance.json` inside the selected output directory.

## License and sources

The generated text and challenge records are project-created. The curated real-comment subset derives from GoEmotions and includes attribution in `data/SOURCES.md`. The project environment variables and corpus construction remain fully local after NumPy is installed.

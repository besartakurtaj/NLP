# Corpus-Driven Normalization of Noisy User-Generated Text for Downstream NLP Tasks

A reproducible Python experiment on one question: does correcting informal English change how accurately a sentiment classifier reads a post? The project includes a controlled experiment, a real Reddit sample, and an interactive demo. All bundled examples were selected for classroom use.

## Run it

Use Python 3.10 or newer. Extract the ZIP, open a terminal in the folder containing `run_project.py`, and run the commands below. On Windows, `py` can replace `python`.

```text
python -m pip install -r requirements.txt
python run_project.py demo
```

Type an English comment, then press Enter. Each row shows the input or normalized text alongside its predicted sentiment. Try more comments in the same session. Press Enter on an empty line to finish. The default demo uses the forum-adapted system.

```text
python run_project.py demo "Nah I dont think the update is good enough"
python run_project.py demo --domain reviews "tbh this app is enjyoable rn!"
python run_project.py evaluate
python -m unittest -v
```

The reviews demo uses the original template-trained classifier and spelling model. The forum demo adds real training comments, learns supported expansions, and uses a confidence threshold selected on forum development data. Both demos train locally at startup. Once NumPy is installed, the experiment runs offline on a CPU. Evaluation regenerates the corpus, results and report. To keep a separate reproduction, use `python run_project.py evaluate --output reproduced`.

## Data

| Data source | Train | Development | Test | Purpose |
|---|---:|---:|---:|---|
| Generated English reviews | 432 | 144 | 288 | Known clean references and controlled error types |
| Separately written challenge posts | 0 | 0 | 24 | Negation, mixed opinions and unfamiliar topics |
| Selected GoEmotions comments | 160 | 40 | 130 | Natural language, domain adaptation and held-out evaluation |

The forum test includes 20 comments from the pilot and 110 additional comments. All three forum splits are balanced by sentiment and use distinct comment IDs and texts. The data retain original emotion labels and include project-specific polarity labels and normalization references. See `data/SOURCES.md` for selection and attribution.

## Read the results

Open `REPORT.md` for accuracy, macro F1, word error rate, confidence intervals for the paired forum comparison, and examples where a prediction changed. The report distinguishes two comparisons. Holding the raw test input fixed measures the effect of adding forum training data. Holding the forum-trained classifier fixed measures the effect of preprocessing those same posts.

| File | Purpose |
|---|---|
| `corpus.py` and `data/corpus.jsonl` | Reproducible dataset construction and the complete labeled corpus |
| `data/goemotions_sample.json` | Selected original comments, references, provenance, splits and pilot flags |
| `normalizer.py` | Rules, learned expansions and frequency-based or neural spelling correction |
| `sentiment.py` | TF-IDF word features and binary logistic regression |
| `run_project.py` | Interactive demo, training, experiments, report generation |
| `results/predictions.csv` | Every held-out post, model outputs and predictions. The columns starting with `forum_` belong to the forum-trained classifier experiment. |
| `results/metrics.json` | Development sweeps, metrics and confusion matrices. The `forum_adaptation` entry also records the learned rules and results by subset. |
| `test_project.py` | Tests for data separation, rule induction, normalization, classifier behavior and metrics |

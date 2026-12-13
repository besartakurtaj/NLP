"""Train, evaluate, and demonstrate the normalization pipeline."""
import argparse
import csv
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path

# Tiny matrix operations run faster without a separate BLAS thread pool.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from corpus import SEED, build_corpus
from normalizer import Normalizer, learn_forum_rules
from sentiment import SentimentClassifier
from textops import edit_distance, words

MODES = ("raw", "rules", "frequency", "neural", "reference")
LABELS = ("negative", "positive")
NAMES = {
    "raw": "Raw noisy text",
    "rules": "Rules only",
    "frequency": "Rules + frequency channel",
    "neural": "Rules + neural channel",
    "reference": "Clean reference",
}
MARGINS = (0.0, .25, .5, .75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0)


def transformed(records, normalizer, mode, margin=0.0):
    if mode == "reference":
        return [record.clean for record in records]
    return [normalizer.normalize(record.raw, mode, margin) for record in records]


def normalization_metrics(records, texts):
    references = [words(record.clean) for record in records]
    hypotheses = [words(text) for text in texts]
    clean_indices = [i for i, record in enumerate(records) if words(record.raw) == references[i]]
    changed_indices = [i for i in range(len(records)) if i not in clean_indices]
    matches = [hyp == ref for hyp, ref in zip(hypotheses, references)]
    reference_count = sum(map(len, references))
    return {
        "wer": sum(edit_distance(hyp, ref) for hyp, ref in
                   zip(hypotheses, references)) / reference_count,
        "exact_match": sum(matches) / len(matches),
        "changed_exact_match": sum(matches[i] for i in changed_indices) / len(changed_indices)
        if changed_indices else None,
        "clean_retention": sum(matches[i] for i in clean_indices) / len(clean_indices)
        if clean_indices else None,
        "changed_count": len(changed_indices),
        "clean_count": len(clean_indices),
    }


def tune(normalizer, dev):
    margins = {}
    sweep = []
    for mode in ("frequency", "neural"):
        for margin in MARGINS:
            metrics = normalization_metrics(dev, transformed(dev, normalizer, mode, margin))
            sweep.append({"mode": mode, "margin": margin, **metrics})
        best = min((row for row in sweep if row["mode"] == mode),
                   key=lambda row: (row["wer"], -row["exact_match"], -row["margin"]))
        margins[mode] = best["margin"]
    return margins, sweep


def sentiment_metrics(gold, predicted):
    counts = Counter(zip(gold, predicted))
    f1 = []
    for label in LABELS:
        true_positive = counts[label, label]
        actual = sum(counts[label, pred] for pred in LABELS)
        prediction_count = sum(counts[true, label] for true in LABELS)
        size = actual + prediction_count
        f1.append(2 * true_positive / size if size else 0.0)
    return {
        "accuracy": sum(counts[label, label] for label in LABELS) / len(gold),
        "macro_f1": sum(f1) / len(f1),
        "confusion_matrix": [[counts[true, pred] for pred in LABELS] for true in LABELS],
    }


def evaluate_split(rows, normalizer, margins, fixed_model, end_to_end):
    gold = [row.label for row in rows]
    metrics = {}
    predictions = [{"id": row.id, "split": row.split, "template": row.template, "label": row.label}
                   for row in rows]
    for mode in MODES:
        texts = transformed(rows, normalizer, mode, margins.get(mode, 0.0))
        fixed = fixed_model.predict(texts)
        matched = end_to_end[mode].predict(texts)
        metrics[mode] = {
            **normalization_metrics(rows, texts),
            "fixed_training": sentiment_metrics(gold, fixed),
            "matched_training": sentiment_metrics(gold, matched),
        }
        for prediction, text, pred_fixed, pred_matched in zip(predictions, texts, fixed, matched):
            prediction[f"{mode}_text"] = text
            prediction[f"{mode}_fixed"] = str(pred_fixed)
            prediction[f"{mode}_matched"] = str(pred_matched)
    for key, suffix in (("fixed_training", "fixed"), ("matched_training", "matched")):
        raw_correct = [row[f"raw_{suffix}"] == row["label"] for row in predictions]
        raw_accuracy = metrics["raw"][key]["accuracy"]
        for mode in MODES:
            corrected = [row[f"{mode}_{suffix}"] == row["label"] for row in predictions]
            metrics[mode][key]["accuracy_delta_pp"] = 100 * (
                metrics[mode][key]["accuracy"] - raw_accuracy
            )
            metrics[mode][key]["flips_to_correct"] = sum(not a and b
                                                       for a, b in zip(raw_correct, corrected))
            metrics[mode][key]["flips_to_wrong"] = sum(a and not b
                                                     for a, b in zip(raw_correct, corrected))
    return metrics, predictions


def percent(value):
    return f"{100 * value:.2f}%" if value is not None else "n/a"


def fit_forum_models(records):
    training = records["train"] + records["forum_train"]
    learned = learn_forum_rules(records["forum_train"])
    normalizer = Normalizer(training, learned)
    margins, sweep = tune(normalizer, records["forum_dev"])
    classifier = SentimentClassifier().fit([row.clean for row in training],
                                            [row.label for row in training])
    return normalizer, classifier, margins, sweep, learned


def paired_effect(raw, normalized, labels):
    """Percentile bootstrap of the paired accuracy difference, in percentage points."""
    gold = np.asarray(labels)
    gains = (np.asarray(normalized) == gold).astype(int) - (np.asarray(raw) == gold).astype(int)
    rng = np.random.default_rng(SEED)
    sampled = rng.choice(gains, size=(5000, len(gains)), replace=True).mean(axis=1) * 100
    return {"delta_pp": float(100 * gains.mean()),
            "interval_pp": np.percentile(sampled, [2.5, 97.5]).tolist(),
            "corrected": int((gains == 1).sum()), "harmed": int((gains == -1).sum())}


def evaluate_forum(records, original, original_margins, predictions):
    adapted, classifier, margins, sweep, learned = fit_forum_models(records)
    rows = records["reddit"]
    gold = [row.label for row in rows]
    modes = {
        "Raw": [row.raw for row in rows],
        "Original neural": transformed(rows, original, "neural", original_margins["neural"]),
        "Adapted rules": transformed(rows, adapted, "rules"),
        "Adapted frequency": transformed(rows, adapted, "frequency", margins["frequency"]),
        "Adapted neural": transformed(rows, adapted, "neural", margins["neural"]),
        "Reference": [row.clean for row in rows],
    }
    by_id = {row["id"]: row for row in predictions}
    outcomes = {name: classifier.predict(texts).tolist() for name, texts in modes.items()}
    results = {}
    for name, texts in modes.items():
        predicted = outcomes[name]
        results[name] = {**normalization_metrics(rows, texts), **sentiment_metrics(gold, predicted),
                         **paired_effect(outcomes["Raw"], predicted, gold)}
        prefix = "forum_" + name.lower().replace(" ", "_")
        for row, text, label in zip(rows, texts, predicted):
            by_id[row.id].update({prefix + "_text": text, prefix + "_prediction": label})
    slices = {}
    for name, indices in {
        "Lexically noisy": [i for i, row in enumerate(rows) if words(row.raw) != words(row.clean)],
        "Already clean": [i for i, row in enumerate(rows) if words(row.raw) == words(row.clean)],
        "New since pilot": [i for i, row in enumerate(rows) if not row.original_pilot],
    }.items():
        sub_gold = [gold[i] for i in indices]
        raw = [outcomes["Raw"][i] for i in indices]
        normalized = [outcomes["Adapted neural"][i] for i in indices]
        slices[name] = {"n": len(indices), "raw_accuracy": sentiment_metrics(sub_gold, raw)["accuracy"],
                        "neural_accuracy": sentiment_metrics(sub_gold, normalized)["accuracy"],
                        **paired_effect(raw, normalized, sub_gold)}
    beyond_rules = sum(words(a) != words(b) for a, b in
                       zip(modes["Adapted rules"], modes["Adapted neural"]))
    return {"margins": margins, "development_sweep": sweep, "learned_rules": learned,
            "neural_changes_beyond_rules": beyond_rules,
            "methods": results, "slices": slices}


def forum_tables(result):
    lines = [
        "| Preprocessing | Word error rate | Sentiment accuracy | Macro F1 | Net change (pp) | Fixed / harmed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in result["methods"].items():
        lines.append(f"| {name} | {percent(m['wer'])} | {percent(m['accuracy'])} | "
                     f"{m['macro_f1']:.4f} | {m['delta_pp']:+.2f} | {m['corrected']} / {m['harmed']} |")
    lines += ["", "| Subset | Comments | Raw accuracy | Adapted neural accuracy |",
              "|---|---:|---:|---:|"]
    for name, subset in result["slices"].items():
        lines.append(f"| {name} | {subset['n']} | {percent(subset['raw_accuracy'])} | "
                     f"{percent(subset['neural_accuracy'])} |")
    return "\n".join(lines)


def forum_examples(predictions):
    lines = ["| Input | Adapted neural output | Raw prediction | New prediction | Source label |",
             "|---|---|---|---|---|"]
    flips = [r for r in predictions if r["split"] == "reddit" and
             r["forum_raw_prediction"] != r["forum_adapted_neural_prediction"]]
    for row in flips:
        cols = ["raw_text", "forum_adapted_neural_text", "forum_raw_prediction",
                "forum_adapted_neural_prediction", "label"]
        lines.append("| " + " | ".join(row[c].replace("|", r"\|") for c in cols) + " |")
    if not flips:
        return "The raw and adapted neural pipelines assigned the same sentiment to every comment."
    return "\n".join(lines)


def compact_table(results, protocol):
    header = [
        "| Method | Accuracy | Macro F1 | Change vs. raw (pp) | Fixed / harmed predictions |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        stats = results[mode][protocol]
        header.append(f"| {NAMES[mode]} | {percent(stats['accuracy'])} | "
                      f"{stats['macro_f1']:.4f} | {stats['accuracy_delta_pp']:+.2f} | "
                      f"{stats['flips_to_correct']} / {stats['flips_to_wrong']} |")
    return "\n".join(header)


def normalization_table(results):
    header = [
        "| Method | Word error rate | Exact match | Exact match on noisy posts | Clean posts preserved |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES[:-1]:
        row = results[mode]
        header.append(f"| {NAMES[mode]} | {percent(row['wer'])} | {percent(row['exact_match'])} | "
                      f"{percent(row['changed_exact_match'])} | {percent(row['clean_retention'])} |")
    return "\n".join(header)


def outcome(delta):
    if abs(delta) < .00001:
        return "left accuracy unchanged at the reported precision"
    direction = "increased" if delta > 0 else "decreased"
    return f"{direction} accuracy by {abs(delta):.2f} percentage points"


def examples_table(predictions):
    def exact(row, mode):
        return words(row[f"{mode}_text"]) == words(row["reference_text"])

    success = next((row for row in predictions if not exact(row, "rules") and
                    exact(row, "neural")), None)
    failure = next((row for row in predictions if not exact(row, "neural") and
                    words(row["neural_text"]) != words(row["rules_text"])), None)
    fixed = next((row for row in predictions if row["raw_fixed"] != row["label"] and
                  row["neural_fixed"] == row["label"]), None)
    difficult = next((row for row in predictions if row["split"] == "challenge" and
                      row["reference_fixed"] != row["label"]), None)
    lines = ["| Example | Noisy input | Rules output | Neural output | Reference |",
             "|---|---|---|---|---|"]
    for description, row in (("Spelling recovered", success),
                             ("Unresolved spelling", failure),
                             ("Sentiment corrected", fixed),
                             ("Sentiment error even on clean text", difficult)):
        if row:
            cells = [row[f"{mode}_text"].replace("|", r"\|")
                     for mode in ("raw", "rules", "neural", "reference")]
            detail = f"{row['raw_fixed']} → {row['neural_fixed']}, label {row['label']}"
            lines.append(f"| {description} ({row['id']}, {detail}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(summary, predictions):
    data = summary["counts"]
    margin = summary["margins"]
    test = summary["results"]["test"]
    stress = summary["results"]["challenge"]
    fixed = test["neural"]["fixed_training"]
    matched = test["neural"]["matched_training"]
    challenge = stress["neural"]["fixed_training"]
    difference = 100 * (test["neural"]["fixed_training"]["accuracy"] -
                        test["frequency"]["fixed_training"]["accuracy"])
    wer_gap = 100 * (test["neural"]["wer"] - test["frequency"]["wer"])
    forum = summary["results"]["reddit"]
    forum_delta = forum["neural"]["fixed_training"]["accuracy_delta_pp"]
    forum_matrix = forum["neural"]["fixed_training"]["confusion_matrix"]
    forum_positive = sum(row[1] for row in forum_matrix)
    adapted = summary["forum_adaptation"]
    adapted_raw = adapted["methods"]["Raw"]
    adapted_neural = adapted["methods"]["Adapted neural"]
    lower, upper = adapted_neural["interval_pp"]
    return f"""# Corpus-Driven Normalization of Noisy User-Generated Text for Downstream NLP Tasks

## Abstract

This project tests whether normalizing informal English improves downstream sentiment classification. A rule layer expands abbreviations and slang and collapses repeated letters. A neural noisy-channel decoder ranks spelling candidates using a learned character-edit likelihood and a corpus-based context prior. On {data['test']} held-out, template-generated posts, the neural hybrid reduced word error rate from {percent(test['raw']['wer'])} to {percent(test['neural']['wer'])} and {outcome(fixed['accuracy_delta_pp'])} with a fixed classifier trained on clean text. With matching preprocessing at train and test time, the hybrid {outcome(matched['accuracy_delta_pp'])} relative to the corresponding raw pipeline. On the {data['challenge']}-post hand-written challenge, it {outcome(challenge['accuracy_delta_pp'])} with the fixed classifier.

On {data['reddit']} real Reddit comments, the classifier trained on clean template posts scored {percent(forum['raw']['fixed_training']['accuracy'])} on raw input. Training the same classifier architecture with {data['forum_train']} additional real comments yielded {percent(adapted_raw['accuracy'])} on that same raw input. With the latter classifier held fixed, the forum-adapted neural normalizer yielded {percent(adapted_neural['accuracy'])}.

## Research question

How much does lexical normalization change positive/negative sentiment accuracy, and does a word-conditioned neural edit model improve on a global-frequency edit model?

## Corpus

The controlled corpus uses profanity-free English forum-style examples. It contains {data['train'] + data['dev'] + data['test']} posts generated from original templates about apps, games, courses, and similar topics. Each record has an input post, a clean reference, and a sentiment label. The generator applies abbreviations, letter deletion, repetition, adjacent transposition, and substitution. It often targets the main opinion word so the experiment probes sentiment-bearing noise.

The splits contain {data['train']} training, {data['dev']} development, and {data['test']} test posts. They are balanced by sentiment. Each sentence pattern belongs to one split. Canonical domain and sentiment vocabulary is intentionally shared, but each generated canonical-word/spelling-variant pair belongs to a single split. The generated corpus is deterministic with seed {SEED}. A separate balanced set of {data['challenge']} manually written posts examines topics and sentence structures beyond the templates.

## Method

1. **Raw baseline.** Use the input as written.
2. **Rules only.** Expand forms such as `tbh` and `rn`, and collapse long runs of a character when the training vocabulary identifies one standard spelling.
3. **Frequency channel.** After rules, consider candidates within one supported spelling operation and score each candidate using the global distribution of spelling operations estimated from training data.
4. **Neural channel.** Replace the global edit distribution with a multilayer perceptron containing a 24-unit tanh hidden layer. It predicts five operation probabilities from letter frequencies, first/last letter, length, and character diversity. Training minimizes weighted cross-entropy over observed clean-to-noisy edit pairs.
5. **Clean reference.** Feed the reference text into the sentiment model as an additional comparison.

For a candidate clean word *c*, the decoder ranks by `log P(noisy | c) + log P(c | context)`. The edit likelihood sums over possible edits weighted by the learned operation probabilities, with edit outcomes treated as equally likely within an operation. The context prior interpolates training unigram and smoothed left/right bigram probabilities. Both channel variants keep known words unchanged and can abstain when the winning score has a small lead. Development-set word error rate selected score margins of {margin['frequency']:g} for the frequency channel and {margin['neural']:g} for the neural channel. The test and challenge sets were used for evaluation.

The sentiment classifier uses TF-IDF word unigrams and bigrams with L2-regularized logistic regression. The **fixed classifier** is trained on clean training references once, then reused for every input condition, isolating the effect of preprocessing at inference. The **matched pipeline** fits one classifier per input condition using that condition's training representation. All scores compare the same held-out posts within each set.

## Results on held-out template posts

Word error rate is total word-level edit distance divided by the reference word count. Exact match is the fraction of posts whose word sequences match the reference. Both measurements ignore punctuation and case. There were {test['raw']['changed_count']} noisy posts and {test['raw']['clean_count']} posts that already matched the reference.

{normalization_table(test)}

### Fixed sentiment classifier

{compact_table(test, 'fixed_training')}

### Sentiment classifier with matched training and test preprocessing

{compact_table(test, 'matched_training')}

Macro F1 averages the positive and negative class F1 values. The final column counts raw errors corrected and raw correct predictions lost, respectively. Against the frequency-channel ablation, the neural channel changed fixed-classifier accuracy by {difference:+.2f} percentage points and word error rate by {wer_gap:+.2f} percentage points.

## Hand-written challenge

{normalization_table(stress)}

### Fixed sentiment classifier

{compact_table(stress, 'fixed_training')}

### Sentiment classifier with matched training and test preprocessing

{compact_table(stress, 'matched_training')}

## Real Reddit comments

The evaluation uses {data['reddit']} short comments from the GoEmotions test split, balanced by sentiment. A separate {data['forum_train']} training comments and {data['forum_dev']} development comments come from the upstream training split. The sample was selected for classroom-friendly language and includes a mix of informal forms and conventional spellings. Project references standardize shorthand and spelling while preserving each comment's intended wording. The sentiment labels map admiration, gratitude, and joy to positive, and annoyance, disappointment, disapproval, and sadness to negative. Contributors to GoEmotions supplied the emotion labels. The final test includes the 20 comments from the original pilot. The new comments are also scored separately below. [GoEmotions dataset](https://github.com/google-research/google-research/tree/master/goemotions)

### Transfer from the template corpus

{normalization_table(forum)}

{compact_table(forum, 'fixed_training')}

With training restricted to the template corpus, normalization {outcome(forum_delta)}. The classifier predicted positive for {forum_positive} of {data['reddit']} normalized comments, including {forum_matrix[0][1]} labeled negative.

### Training with real comments

The next comparison holds one sentiment classifier fixed across all rows. It was trained on the clean references of the template training set plus the {data['forum_train']} forum training comments. Comparing its raw-input score with the raw-input score above isolates the effect of adding real classifier training examples. Comparing rows within the table isolates the effect of changing preprocessing.

The adapted normalizer adds word and context counts from real training references. It also learns shorthand expansions from aligned training pairs. It accepts a new expansion after two distinct posts agree, provided the source token never appears in a training forum reference and has no competing aligned expansion. The character-edit network still learns its operation probabilities from the generated training pairs. The {data['forum_dev']} forum development comments select the two decoding thresholds. This experiment learned {len(adapted['learned_rules'])} shorthand rules.

{forum_tables(adapted)}

The forum development set selected a margin of {adapted['margins']['neural']:g} for neural decoding. After the rules ran, the decoder changed the word sequence of {adapted['neural_changes_beyond_rules']} additional test comments. The rules-only row shows how much of the lexical improvement came from those rules.

The adapted neural pipeline corrected {adapted_neural['corrected']} raw sentiment errors and lost {adapted_neural['harmed']} previously correct predictions. Its paired accuracy difference was {adapted_neural['delta_pp']:+.2f} percentage points. A 5,000-resample paired bootstrap over these comments gave a descriptive 95% interval of [{lower:+.2f}, {upper:+.2f}] points. The sample favors short comments and selected vocabulary. The interval describes variation within this sample and cannot account for selection bias.

### Real comments whose sentiment prediction changed

{forum_examples(predictions)}

Expanding an abbreviation can restore a meaningful cue or give a familiar word a different weight. The features include pairs of neighboring words, so expanding one token can change several features at once.

## Error analysis

{examples_table(predictions)}

Spelling recovery and sentiment classification are distinct outcomes. A corrected word can restore an opinion feature, while syntactic negation and mixed sentiment can still confuse a classifier that uses short word features. Inspect `results/predictions.csv` for every case and `results/metrics.json` for confusion matrices in negative, positive order.

## Limitations

The template corpus is synthetic. The handcrafted challenge is small and should be read as a descriptive stress test. Shared canonical vocabulary and direct opinion cues make the main experiment easier than a real forum setting. Both spelling decoders are restricted to a training-derived vocabulary and one edit; they can miss unseen words, context-sensitive abbreviations, real-word typos, and multiple simultaneous edits. The experiment studies English binary sentiment only. Its measured changes apply to these datasets and classifiers.

## References

- Demszky, D., et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL. [ACL Anthology](https://aclanthology.org/2020.acl-main.372/)
- Brill, E., and Moore, R. C. (2000). An Improved Error Model for Noisy Channel Spelling Correction. ACL. [ACL Anthology](https://aclanthology.org/P00-1037/)
- Han, B., and Baldwin, T. (2011). Lexical Normalisation of Short Text Messages: Makn Sens a #twitter. ACL. [ACL Anthology](https://aclanthology.org/P11-1038/)
- Baldwin, T., and Li, Y. (2015). An In-depth Analysis of the Effect of Text Normalization in Social Media. NAACL. [ACL Anthology](https://aclanthology.org/N15-1045/)
"""


def experiment(records, normalizer, margins, sweep, output):
    training = records["train"]
    labels = [row.label for row in training]
    classifiers = {
        mode: SentimentClassifier().fit(
            transformed(training, normalizer, mode, margins.get(mode, 0.0)), labels)
        for mode in MODES
    }
    summary = {
        "seed": SEED, "counts": {split: len(rows) for split, rows in records.items()},
        "sentiment_labels": LABELS, "margins": margins, "development_sweep": sweep, "results": {},
    }
    predictions = []
    for split in ("test", "challenge", "reddit"):
        summary["results"][split], split_predictions = evaluate_split(
            records[split], normalizer, margins, classifiers["reference"], classifiers
        )
        predictions.extend(split_predictions)
    summary["forum_adaptation"] = evaluate_forum(records, normalizer, margins, predictions)

    data_path = output / "data"
    results_path = output / "results"
    data_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)
    with (data_path / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for rows in records.values():
            for record in rows:
                handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    with (results_path / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = dict.fromkeys(key for row in predictions for key in row)
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(predictions)
    (results_path / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(report(summary, predictions), encoding="utf-8")
    for split, scores in summary["results"].items():
        print(f"\n{split.upper()} ({len(records[split])} posts)")
        print(compact_table(scores, "fixed_training"))
    print("\nFORUM-TRAINED CLASSIFIER")
    print(forum_tables(summary["forum_adaptation"]))
    print(f"\nCorpus, predictions, metrics, and report written to {output.resolve()}")


def fit_demo_system(records, domain):
    """Use the same fitted system for the demo and performance benchmark."""
    if domain == "forum":
        normalizer, classifier, margins, _, _ = fit_forum_models(records)
    else:
        normalizer = Normalizer(records["train"])
        margins, _ = tune(normalizer, records["dev"])
        classifier = SentimentClassifier().fit(
            [r.clean for r in records["train"]], [r.label for r in records["train"]])
    return normalizer, classifier, margins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    evaluate = subcommands.add_parser("evaluate", help="reproduce the full experiment")
    evaluate.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    demo = subcommands.add_parser("demo", help="normalize a post and classify its sentiment")
    demo.add_argument("text", nargs="?", help="omit to type multiple posts interactively")
    demo.add_argument("--domain", choices=("forum", "reviews"), default="forum",
                      help="choose the forum-adapted system or the original review-style system")
    benchmark = subcommands.add_parser("benchmark", help="measure runtime, CPU time and traced memory")
    benchmark.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    benchmark.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.command == "benchmark" and args.repeats < 1:
        parser.error("--repeats must be at least 1.")

    records = {split: [] for split in ("train", "dev", "test", "challenge", "reddit",
                                       "forum_train", "forum_dev")}
    for record in build_corpus():
        records[record.split].append(record)
    if args.command == "evaluate":
        normalizer = Normalizer(records["train"])
        margins, sweep = tune(normalizer, records["dev"])
        experiment(records, normalizer, margins, sweep, args.output)
    elif args.command == "benchmark":
        from benchmark import run_benchmark
        run_benchmark(records, fit_demo_system, args.output, args.repeats)
    else:
        normalizer, classifier, margins = fit_demo_system(records, args.domain)

        def display(post):
            for mode in MODES[:-1]:
                text = normalizer.normalize(post, mode, margins.get(mode, 0.0))
                label = classifier.predict([text])[0]
                print(f"{NAMES[mode]:26} [{label:8}] {text}")
        if args.text is not None:
            if not args.text.strip():
                parser.error("Please enter a nonempty post.")
            display(args.text)
            return
        print(f"Domain: {args.domain}. Type an English post. Press Enter on an empty line to finish.")
        while True:
            try:
                post = input("\nPost> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not post:
                break
            display(post)


if __name__ == "__main__":
    main()

"""Regression checks for split isolation and the core NLP pipeline."""
from collections import Counter
import unittest

from run_project import normalization_metrics, paired_effect, sentiment_metrics, tune, transformed
from corpus import Record, build_corpus
from normalizer import Normalizer, learn_forum_rules
from sentiment import SentimentClassifier
from textops import edits, words


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(build_corpus())
        cls.splits = {name: [row for row in cls.rows if row.split == name]
                      for name in ("train", "dev", "test", "challenge", "reddit",
                                   "forum_train", "forum_dev")}
        cls.normalizer = Normalizer(cls.splits["train"])

    def test_corpus_is_balanced_and_reproducible(self):
        self.assertEqual(self.rows, list(build_corpus()))
        self.assertEqual(len({row.id for row in self.rows}), len(self.rows))
        for subset in self.splits.values():
            counts = Counter(row.label for row in subset)
            self.assertEqual(counts["negative"], counts["positive"])

    def test_templates_and_spelling_variants_stay_in_their_split(self):
        test_sets = {}
        for name in ("train", "dev", "test"):
            rows = self.splits[name]
            test_sets[name] = (
                {row.template for row in rows},
                {(canonical, noisy) for row in rows for canonical, noisy, operation
                 in row.pairs if operation != "keep"},
                {tuple(words(row.clean)) for row in rows},
            )
        for first, second in (("train", "test"), ("train", "dev"), ("dev", "test")):
            for left, right in zip(test_sets[first], test_sets[second]):
                self.assertTrue(left.isdisjoint(right))

    def test_noise_pairs_match_declared_operations(self):
        for row in self.rows:
            for canonical, noisy, operation in row.pairs:
                self.assertIn(noisy, edits(canonical, operation))

    def test_forum_splits_have_disjoint_comments(self):
        observed = set()
        for split, size in (("forum_train", 160), ("forum_dev", 40), ("reddit", 130)):
            rows = self.splits[split]
            self.assertEqual(len(rows), size)
            sequences = {tuple(words(text)) for row in rows for text in (row.raw, row.clean)}
            self.assertTrue(observed.isdisjoint(sequences))
            observed.update(sequences)
        self.assertEqual(sum(row.original_pilot for row in self.splits["reddit"]), 20)

    def test_expansion_requires_consistent_support(self):
        pairs = [("thnx again", "thanks again"), ("thnx everyone", "thanks everyone"),
                 ("ur answer", "your answer"), ("ur welcome", "you are welcome"),
                 ("prob helpful", "probably helpful")]
        rows = [Record(str(i), "forum_train", "", "positive", raw, ref)
                for i, (raw, ref) in enumerate(pairs)]
        self.assertEqual(learn_forum_rules(rows), {"thnx": "thanks"})

    def test_paired_changes_keep_both_directions(self):
        effect = paired_effect(["positive", "negative", "negative"],
                               ["negative", "positive", "negative"],
                               ["negative", "negative", "positive"])
        self.assertEqual((effect["corrected"], effect["harmed"], effect["delta_pp"]), (1, 1, 0))

    def test_rules_keep_spacing_and_protected_tokens(self):
        source = "TBH, very slooow!  Send @Sam #Study https://example.org/tbh"
        expected = "TO BE HONEST, very slow!  Send @Sam #Study https://example.org/tbh"
        self.assertEqual(self.normalizer.normalize(source, "rules"), expected)
        self.assertEqual(self.normalizer.normalize("I am fine w/ a pause.", "rules"),
                         "I am fine with a pause.")

    def test_neural_channel_corrects_a_transposition(self):
        margins, _ = tune(self.normalizer, self.splits["dev"])
        source = "tbh this app is enjyoable rn!"
        expected = "to be honest this app is enjoyable right now!"
        self.assertEqual(self.normalizer.normalize(source, "neural", margins["neural"]), expected)
        self.assertAlmostEqual(self.normalizer.neural.probabilities("enjoyable").sum(), 1)

    def test_reference_has_zero_word_error_rate(self):
        held_out = self.splits["test"]
        references = transformed(held_out, self.normalizer, "reference")
        metrics = normalization_metrics(held_out, references)
        self.assertEqual(metrics["wer"], 0)
        self.assertEqual(metrics["exact_match"], 1)

    def test_classifier_learns_binary_sentiment(self):
        model = SentimentClassifier().fit(
            ["great course", "really great", "slow course", "really slow"],
            ["positive", "positive", "negative", "negative"],
        )
        self.assertEqual(list(model.predict(["great app", "slow app"])),
                         ["positive", "negative"])
        metrics = sentiment_metrics(["negative", "positive"], ["negative", "negative"])
        self.assertEqual(metrics["confusion_matrix"], [[1, 0], [1, 0]])
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)


if __name__ == "__main__":
    unittest.main()

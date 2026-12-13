"""Rule normalization and a neural noisy-channel spelling decoder."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import math
import re

import numpy as np

from corpus import SLANG
from textops import EDIT_NAMES, LETTERS, TOKEN, edits, words

RULE_PATTERN = re.compile(
    r"https?://[^\s]+|[@#]\w+|(?<!\w)w/(?!\w)|" + TOKEN.pattern,
    re.UNICODE,
)
REPEATED = re.compile(r"([a-z])\1{2,}")


def match_case(source, replacement):
    if source.isupper() and len(source) > 1:
        return replacement.upper()
    if source[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def channel_features(word):
    counts = np.array([word.count(char) for char in LETTERS], dtype=float)
    first = np.array([word[0] == char for char in LETTERS], dtype=float)
    last = np.array([word[-1] == char for char in LETTERS], dtype=float)
    return np.r_[counts / len(word) * 3, first, last, len(word) / 10,
                 len(set(word)) / len(word)]


def softmax(logits):
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


class NeuralChannel:
    """One hidden tanh layer estimates operation probabilities given a clean word."""
    def fit(self, observations, seed=47):
        words_seen = sorted(observations)
        inputs = np.array([channel_features(word) for word in words_seen])
        counts = np.array([observations[word] for word in words_seen], dtype=float)
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, .12, (inputs.shape[1], 24))
        self.b1 = np.zeros(24)
        self.w2 = rng.normal(0, .12, (24, len(EDIT_NAMES)))
        self.b2 = np.zeros(len(EDIT_NAMES))
        counts_by_word = counts.sum(axis=1, keepdims=True)
        for _ in range(400):
            hidden = np.tanh(inputs @ self.w1 + self.b1)
            probs = softmax(hidden @ self.w2 + self.b2)
            grad_logits = (probs * counts_by_word - counts) / counts.sum()
            grad_hidden = (grad_logits @ self.w2.T) * (1 - hidden ** 2)
            self.w2 -= .6 * (hidden.T @ grad_logits + .0005 * self.w2)
            self.b2 -= .6 * grad_logits.sum(axis=0)
            self.w1 -= .6 * (inputs.T @ grad_hidden + .0005 * self.w1)
            self.b1 -= .6 * grad_hidden.sum(axis=0)
        return self

    def probabilities(self, word):
        hidden = np.tanh(channel_features(word) @ self.w1 + self.b1)
        return softmax((hidden @ self.w2 + self.b2)[None, :])[0]


def learn_forum_rules(records):
    """Accept an unambiguous expansion supported by two or more distinct posts."""
    votes = defaultdict(Counter)
    known = set()
    for row in records:
        raw, reference = words(row.raw), words(row.clean)
        known.update(reference)
        align = SequenceMatcher(None, raw, reference, autojunk=False)
        seen = set()
        for tag, a, b, c, d in align.get_opcodes():
            if tag == "replace" and b - a == 1 and 1 <= d - c <= 4:
                seen.add((raw[a], " ".join(reference[c:d])))
        for word, replacement in sorted(seen):
            votes[word][replacement] += 1
    return {word: next(iter(counts)) for word, counts in votes.items()
            if len(counts) == 1 and sum(counts.values()) >= 2
            and word not in known and word not in SLANG}


class Normalizer:
    def __init__(self, training, extra_rules=None):
        self.rules = {**SLANG, **(extra_rules or {})}
        self.unigrams = Counter()
        self.following = defaultdict(Counter)
        self.preceding = defaultdict(Counter)
        observations = defaultdict(lambda: np.zeros(len(EDIT_NAMES)))
        for record in training:
            clean = words(record.clean)
            self.unigrams.update(clean)
            for left, right in zip(["<start>"] + clean, clean + ["<end>"]):
                self.following[left][right] += 1
                self.preceding[right][left] += 1
            for canonical, _, operation in record.pairs:
                observations[canonical][EDIT_NAMES.index(operation)] += 1
        self.total = sum(self.unigrams.values())
        self.neural = NeuralChannel().fit(observations)
        frequency = np.sum(list(observations.values()), axis=0) + 1
        self.frequency = frequency / frequency.sum()
        self.candidates = defaultdict(dict)
        for clean in sorted(self.unigrams):
            if len(clean) < 2 or not clean.isascii() or not clean.isalpha():
                continue
            probabilities = self.neural.probabilities(clean)
            for index, operation in enumerate(EDIT_NAMES[1:], 1):
                outcomes = list(edits(clean, operation))
                for noisy, count in Counter(outcomes).items():
                    if len(noisy) < 3 or noisy in self.unigrams:
                        continue
                    likelihoods = self.candidates[noisy].setdefault(clean, np.zeros(2))
                    likelihoods += (count / len(outcomes)) * np.array(
                        [self.frequency[index], probabilities[index]]
                    )

    def prior(self, clean, left, right):
        unigram = self.unigrams[clean] / self.total
        left_counts = self.following.get(left, {})
        right_counts = self.preceding.get(right, {})
        left_prob = (left_counts.get(clean, 0) + 6 * unigram) / (sum(left_counts.values()) + 6)
        right_prob = (right_counts.get(clean, 0) + 6 * unigram) / (sum(right_counts.values()) + 6)
        return .4 * unigram + .3 * left_prob + .3 * right_prob

    def rule(self, token):
        lower = token.lower()
        if lower in self.rules:
            return match_case(token, self.rules[lower])
        if lower in self.unigrams or not token.isascii() or not token.isalpha():
            return token
        collapsed = {REPEATED.sub(r"\1", lower), REPEATED.sub(r"\1\1", lower)}
        known = collapsed & self.unigrams.keys()
        return match_case(token, next(iter(known))) if len(known) == 1 else token

    @lru_cache(maxsize=16384)
    def best_candidate(self, noisy, left, right, mode):
        column = {"frequency": 0, "neural": 1}[mode]
        scores = sorted(
            ((math.log(likelihoods[column]) + math.log(self.prior(clean, left, right)), clean)
             for clean, likelihoods in self.candidates.get(noisy, {}).items()),
            reverse=True,
        )
        if not scores:
            return noisy, -math.inf
        # A fixed floor lets the decoder abstain even with one candidate.
        alternative = max(math.log(1e-7), scores[1][0] if len(scores) > 1 else -math.inf)
        return scores[0][1], scores[0][0] - alternative

    def normalize(self, text, mode="neural", margin=0.0):
        if mode == "raw":
            return text
        # Expanding the rules first gives the decoder more canonical context.
        ruled = RULE_PATTERN.sub(lambda match: self.rule(match.group()), text)
        if mode == "rules":
            return ruled
        matches = [match for match in RULE_PATTERN.finditer(ruled)
                   if any(char.isalnum() for char in match.group())]
        fragments = []
        previous_end = 0
        for i, match in enumerate(matches):
            token = match.group()
            lower = token.lower()
            replacement = token
            if lower in self.candidates:
                left = matches[i - 1].group().lower() if i else "<start>"
                right = matches[i + 1].group().lower() if i + 1 < len(matches) else "<end>"
                best, lead = self.best_candidate(lower, left, right, mode)
                if lead >= margin and best != lower:
                    replacement = match_case(token, best)
            fragments.extend((ruled[previous_end:match.start()], replacement))
            previous_end = match.end()
        fragments.append(ruled[previous_end:])
        return "".join(fragments)

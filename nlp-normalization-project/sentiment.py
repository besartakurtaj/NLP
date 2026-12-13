"""Binary sentiment classifier with TF-IDF and L2-regularized logistic regression."""
from collections import Counter

import numpy as np

from textops import words


def features(text):
    items = words(text)
    return items + [left + " " + right for left, right in zip(items, items[1:])]


class SentimentClassifier:
    def fit(self, texts, labels):
        documents = [set(features(text)) for text in texts]
        frequency = Counter(feature for document in documents for feature in document)
        self.vocabulary = {feature: index for index, feature in enumerate(sorted(frequency))}
        self.idf = np.array([
            np.log((1 + len(texts)) / (1 + frequency[feature])) + 1
            for feature in self.vocabulary
        ])
        inputs = self.vectorize(texts)
        target = np.array([label == "positive" for label in labels], dtype=float)
        self.weights = np.zeros(inputs.shape[1])
        self.bias = 0.0
        for _ in range(500):
            error = self.probability(inputs) - target
            self.weights -= .8 * (inputs.T @ error / len(inputs) + .001 * self.weights)
            self.bias -= .8 * error.mean()
        return self

    def vectorize(self, texts):
        matrix = np.zeros((len(texts), len(self.vocabulary)))
        for row, text in enumerate(texts):
            for feature, count in Counter(features(text)).items():
                if feature in self.vocabulary:
                    matrix[row, self.vocabulary[feature]] = 1 + np.log(count)
        matrix *= self.idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def probability(self, inputs):
        logits = np.clip(inputs @ self.weights + self.bias, -35, 35)
        return 1 / (1 + np.exp(-logits))

    def predict(self, texts):
        return np.where(self.probability(self.vectorize(texts)) >= .5, "positive", "negative")

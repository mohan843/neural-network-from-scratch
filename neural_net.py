"""A small multilayer perceptron trained with backpropagation."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Sequence

Vector = list[float]
Matrix = list[Vector]


def sigmoid(value: float) -> float:
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + math.exp(-value))


class MLP:
    """One-hidden-layer binary classifier with sigmoid activations."""

    def __init__(self, input_size: int, hidden_size: int = 4, learning_rate: float = 0.8, seed: int = 7) -> None:
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        rng = random.Random(seed)
        limit_in = math.sqrt(6 / (input_size + hidden_size))
        limit_out = math.sqrt(6 / (hidden_size + 1))
        self.weights_hidden = [[rng.uniform(-limit_in, limit_in) for _ in range(input_size)] for _ in range(hidden_size)]
        self.bias_hidden = [0.0] * hidden_size
        self.weights_output = [rng.uniform(-limit_out, limit_out) for _ in range(hidden_size)]
        self.bias_output = 0.0

    def _forward(self, features: Sequence[float]) -> tuple[Vector, float]:
        hidden = [sigmoid(sum(weight * value for weight, value in zip(row, features)) + bias) for row, bias in zip(self.weights_hidden, self.bias_hidden)]
        output = sigmoid(sum(weight * value for weight, value in zip(self.weights_output, hidden)) + self.bias_output)
        return hidden, output

    def fit(self, features: Sequence[Sequence[float]], labels: Sequence[int], epochs: int = 1000) -> list[float]:
        if len(features) != len(labels) or not features:
            raise ValueError("features and labels must have the same non-zero length")
        if any(len(row) != self.input_size for row in features):
            raise ValueError("feature width does not match input_size")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("labels must be binary")
        if epochs < 1:
            raise ValueError("epochs must be positive")
        history = []
        for _ in range(epochs):
            loss = 0.0
            for row, label in zip(features, labels):
                hidden, prediction = self._forward(row)
                prediction = min(1 - 1e-12, max(1e-12, prediction))
                loss += -(label * math.log(prediction) + (1 - label) * math.log(1 - prediction))
                output_delta = prediction - label
                old_output_weights = self.weights_output[:]
                for index in range(self.hidden_size):
                    self.weights_output[index] -= self.learning_rate * output_delta * hidden[index]
                self.bias_output -= self.learning_rate * output_delta
                for index in range(self.hidden_size):
                    hidden_delta = hidden[index] * (1 - hidden[index]) * output_delta * old_output_weights[index]
                    for feature_index, value in enumerate(row):
                        self.weights_hidden[index][feature_index] -= self.learning_rate * hidden_delta * value
                    self.bias_hidden[index] -= self.learning_rate * hidden_delta
            history.append(loss / len(features))
        return history

    def predict_proba(self, features: Sequence[Sequence[float]]) -> Vector:
        if any(len(row) != self.input_size for row in features):
            raise ValueError("feature width does not match input_size")
        return [self._forward(row)[1] for row in features]

    def predict(self, features: Sequence[Sequence[float]], threshold: float = 0.5) -> list[int]:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        return [int(probability >= threshold) for probability in self.predict_proba(features)]


def accuracy(actual: Sequence[int], predicted: Sequence[int]) -> float:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must have the same non-zero length")
    return sum(left == right for left, right in zip(actual, predicted)) / len(actual)


def load_csv(path: str | Path) -> tuple[Matrix, list[int]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("CSV must contain a label column")
        features = [field for field in reader.fieldnames if field != "label"]
        rows, labels = [], []
        for row_number, row in enumerate(reader, start=2):
            try:
                rows.append([float(row[field]) for field in features])
                labels.append(int(row["label"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid row {row_number}") from exc
    if not rows:
        raise ValueError("CSV contains no rows")
    return rows, labels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with numeric features and a binary label")
    parser.add_argument("--hidden-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    features, labels = load_csv(args.input)
    model = MLP(len(features[0]), args.hidden_size, args.learning_rate, args.seed)
    history = model.fit(features, labels, args.epochs)
    predictions = model.predict(features)
    print(f"Samples: {len(features)}")
    print(f"Final training loss: {history[-1]:.4f}")
    print(f"Training accuracy: {accuracy(labels, predictions) * 100:.1f}%")
    print("Predictions: " + ", ".join(map(str, predictions)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

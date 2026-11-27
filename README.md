# Neural Network From Scratch

A dependency-free deep-learning mini-project implementing a one-hidden-layer multilayer perceptron (MLP) with sigmoid activations and backpropagation. The included XOR example demonstrates why nonlinear hidden layers matter.

## Overview

Neural networks learn a mapping by composing weighted transformations and nonlinear activation functions. This project exposes the forward pass, binary cross-entropy loss, gradient calculation, and parameter updates without relying on NumPy, PyTorch, or TensorFlow.

## Problem statement

Train a small binary classifier to learn a nonlinear decision boundary from labeled examples, while keeping the model architecture and optimization steps transparent enough for study.

## Features

- One-hidden-layer MLP for binary classification.
- Sigmoid activations and binary cross-entropy loss.
- Mini-batch-free stochastic gradient updates via backpropagation.
- Xavier-style weight initialization and reproducible seeds.
- Configurable hidden size, learning rate, and epochs.
- CSV loader, CLI, probability predictions, and accuracy metric.
- Unit tests for XOR learning, reproducibility, probabilities, loading, and validation.

## Technology stack

- Python 3.10+
- Deep learning fundamentals
- Multilayer perceptron and backpropagation
- Sigmoid activation and binary cross-entropy
- Python `math`, `random`, `csv`, `argparse`, and `unittest`
- Standard library only

## Installation

```bash
git clone https://github.com/mohan843/neural-network-from-scratch.git
cd neural-network-from-scratch
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain numeric feature columns and a binary `label` column:

```csv
x1,x2,label
0,1,1
```

## Execution

Train on the XOR dataset:

```bash
python neural_net.py data/xor.csv --hidden-size 4 --epochs 2000 --learning-rate 0.8 --seed 7
```

Use the Python API:

```python
from neural_net import MLP

model = MLP(input_size=2, hidden_size=4, learning_rate=0.8, seed=7)
model.fit(features, labels, epochs=2000)
predictions = model.predict(features)
```

## Sample output

```text
Samples: 4
Final training loss: 0.0016
Training accuracy: 100.0%
Predictions: 0, 1, 1, 0
```

Exact loss may vary if the initialization seed, training order, or hyperparameters change.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

The hidden layer computes weighted sums followed by sigmoid activations. The output layer produces a probability. Backpropagation applies the chain rule to calculate how each weight contributed to binary cross-entropy loss, then updates weights in the opposite direction of the gradient.

## Limitations and responsible use

This implementation is designed for education and tiny datasets. It uses plain Python loops, no regularization, no batching, no validation split, and no production-grade numerical safeguards. Neural-network outputs should be evaluated for generalization, calibration, fairness, and robustness before being used in consequential decisions.

## Future improvements

- Add mini-batch gradient descent and momentum.
- Support multiclass softmax classification.
- Add regularization, validation metrics, and early stopping.
- Implement model serialization and learning-curve export.
- Compare the educational implementation with a framework-backed model.

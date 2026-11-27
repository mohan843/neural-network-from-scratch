import unittest

from neural_net import MLP, accuracy, load_csv


class MLPTests(unittest.TestCase):
    def setUp(self):
        self.features = [[0, 0], [0, 1], [1, 0], [1, 1]]
        self.labels = [0, 1, 1, 0]

    def test_learns_xor(self):
        model = MLP(2, hidden_size=4, learning_rate=0.8, seed=7)
        history = model.fit(self.features, self.labels, epochs=2000)
        predictions = model.predict(self.features)
        self.assertLess(history[-1], history[0])
        self.assertGreaterEqual(accuracy(self.labels, predictions), 0.99)

    def test_probability_range(self):
        model = MLP(2, seed=2)
        probabilities = model.predict_proba(self.features)
        self.assertTrue(all(0 <= value <= 1 for value in probabilities))

    def test_reproducible_initialization_and_training(self):
        first = MLP(2, seed=3)
        second = MLP(2, seed=3)
        first.fit(self.features, self.labels, 20)
        second.fit(self.features, self.labels, 20)
        self.assertEqual(first.predict_proba(self.features), second.predict_proba(self.features))

    def test_validation(self):
        with self.assertRaises(ValueError):
            MLP(0)
        with self.assertRaises(ValueError):
            MLP(2).fit([], [], 10)
        with self.assertRaises(ValueError):
            MLP(2).fit(self.features, [0, 1, 2, 0], 10)
        with self.assertRaises(ValueError):
            MLP(2).predict(self.features, 1.0)

    def test_csv_loader(self):
        features, labels = load_csv("data/xor.csv")
        self.assertEqual(features, [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        self.assertEqual(labels, [0, 1, 1, 0])

    def test_accuracy_validation(self):
        with self.assertRaises(ValueError):
            accuracy([], [])


if __name__ == "__main__":
    unittest.main()

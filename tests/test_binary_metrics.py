import unittest

from examples.binary_metrics import binary_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_synthetic_example(self):
        result = binary_metrics([1, 1, 1, 0, 0, 0], [0.9, 0.6, 0.2, 0.8, 0.4, 0.1])
        self.assertEqual([result[k] for k in ("tp", "tn", "fp", "fn")], [2, 2, 1, 1])
        for metric in ("accuracy", "precision", "recall", "f1"):
            self.assertAlmostEqual(result[metric], 2 / 3)
        self.assertAlmostEqual(result["false_positive_rate"], 1 / 3)

    def test_equal_to_threshold_counts_as_fake(self):
        result = binary_metrics([1, 0], [0.5, 0.49], threshold=0.5)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["tn"], 1)

    def test_no_positive_predictions(self):
        result = binary_metrics([1, 0], [0.2, 0.1])
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)

    def test_only_real_labels(self):
        result = binary_metrics([0, 0], [0.1, 0.2])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])
        self.assertEqual(result["false_positive_rate"], 0.0)

    def test_invalid_inputs(self):
        for labels, scores, threshold in [
            ([], [], 0.5), ([0, 1], [0.5], 0.5),
            ([2], [0.5], 0.5), ([True], [0.5], 0.5),
            ([1], [float("nan")], 0.5), ([1], [float("inf")], 0.5),
            ([1], [-0.1], 0.5), ([1], ["0.5"], 0.5),
            ([1], [0.5], 1.1), ([1], [0.5], float("nan")),
        ]:
            with self.subTest(labels=labels, scores=scores, threshold=threshold):
                with self.assertRaises(ValueError):
                    binary_metrics(labels, scores, threshold)


if __name__ == "__main__":
    unittest.main()

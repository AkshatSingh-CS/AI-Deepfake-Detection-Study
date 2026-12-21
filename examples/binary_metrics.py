"""Dependency-free binary detection metrics for a synthetic example.

Label 1 is fake, label 0 is real; larger scores indicate fake media.
The caller must select the decision threshold on validation data only.
"""

import json
import math


def binary_metrics(labels, scores, threshold=0.5):
    """Return counts and metrics at a fixed threshold (scores >= threshold).

    An undefined ratio is represented by None rather than a misleading zero.
    No training, dataset access or inference is performed.
    """
    labels, scores = list(labels), list(scores)
    if not labels or len(labels) != len(scores):
        raise ValueError("labels and scores must be nonempty and equally sized")

    def valid_probability(value):
        return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)

    if not valid_probability(threshold):
        raise ValueError("threshold must be finite and in [0, 1]")
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError("labels must be integers 0 (real) or 1 (fake)")
    if not all(valid_probability(score) for score in scores):
        raise ValueError("scores must be finite and in [0, 1]")

    tp = tn = fp = fn = 0
    for label, score in zip(labels, scores):
        pred = int(score >= threshold)
        if label == 1:
            if pred == 1:
                tp += 1
            else:
                fn += 1
        elif pred == 1:
            fp += 1
        else:
            tn += 1

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "threshold": threshold,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": ratio(tp + tn, len(labels)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
    }


if __name__ == "__main__":
    # Six invented labeled scores, not output from a trained detector.
    labels = [1, 1, 1, 0, 0, 0]
    scores = [0.9, 0.6, 0.2, 0.8, 0.4, 0.1]
    print(json.dumps(binary_metrics(labels, scores), indent=2))

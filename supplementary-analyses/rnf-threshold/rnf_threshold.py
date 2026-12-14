"""Compute RNF threshold sensitivity from class probabilities."""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support


CLASS_NAMES = ("NF", "TWF", "HDF", "PWF", "OSF", "RNF")
RNF_CLASS = CLASS_NAMES.index("RNF")
THRESHOLDS = (0.30, 0.50, 0.70, 0.90)


def rnf_metrics(labels, predictions, decision_rule):
    true_rnf = labels == RNF_CLASS
    predicted_rnf = predictions == RNF_CLASS
    true_positives = int(np.sum(true_rnf & predicted_rnf))
    false_positives = int(np.sum(~true_rnf & predicted_rnf))
    false_negatives = int(np.sum(true_rnf & ~predicted_rnf))
    true_negatives = int(np.sum(~true_rnf & ~predicted_rnf))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[RNF_CLASS], zero_division=0
    )
    non_rnf_count = false_positives + true_negatives
    return {
        "Decision rule": decision_rule,
        "RNF precision": precision[0],
        "RNF recall": recall[0],
        "RNF F1": f1[0],
        "RNF TP": true_positives,
        "RNF FP": false_positives,
        "RNF FN": false_negatives,
        "RNF FPR": false_positives / non_rnf_count if non_rnf_count else np.nan,
        "RNF alarms": true_positives + false_positives,
        "Macro F1": f1_score(
            labels, predictions, labels=np.arange(len(CLASS_NAMES)),
            average="macro", zero_division=0,
        ),
        "NF false alarms": int(np.sum((labels == 0) & (predictions != 0))),
    }


def analyze_thresholds(labels, probabilities):
    labels = np.asarray(labels).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(labels), len(CLASS_NAMES)) or len(labels) == 0:
        raise ValueError("Expected one row of six class probabilities per label.")
    if not np.isfinite(probabilities).all() or not np.isin(labels, range(len(CLASS_NAMES))).all():
        raise ValueError("Expected finite probabilities and true labels from 0 to 5.")

    baseline = probabilities.argmax(axis=1)
    other_probabilities = probabilities.copy()
    other_probabilities[:, RNF_CLASS] = -np.inf
    alternatives = other_probabilities.argmax(axis=1)
    results = [rnf_metrics(labels, baseline, "Original argmax")]
    for threshold in THRESHOLDS:
        predictions = baseline.copy()
        rejected = (baseline == RNF_CLASS) & (probabilities[:, RNF_CLASS] < threshold)
        predictions[rejected] = alternatives[rejected]
        results.append(rnf_metrics(labels, predictions, f"RNF threshold = {threshold:.2f}"))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="CSV with true and NF,TWF,HDF,PWF,OSF,RNF columns.")
    parser.add_argument("--output", help="Optional path for a newly generated results CSV.")
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)
    required_columns = ["true", *CLASS_NAMES]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        parser.error(f"Missing CSV columns: {', '.join(missing)}")
    report = analyze_thresholds(frame["true"], frame[list(CLASS_NAMES)])
    if args.output:
        report.to_csv(args.output, index=False)
    else:
        print(report.to_string(index=False))


if __name__ == "__main__":
    main()

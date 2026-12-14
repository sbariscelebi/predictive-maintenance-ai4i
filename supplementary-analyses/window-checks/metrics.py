"""Compute test-window metrics without TensorFlow."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support)

CLASS_NAMES = ("NF", "TWF", "HDF", "PWF", "OSF", "RNF")


def evaluate_predictions(y_true, y_pred):
    """Return aggregate metrics, per-class metrics, and the confusion matrix.

Macro-F1 averages F1 over all six classes. Balanced accuracy averages recall."""
    labels = np.arange(len(CLASS_NAMES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    nf_total = int(cm[0].sum())
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1.mean()),
        "fault_macro_f1": float(f1[1:].mean()),
        "balanced_accuracy": float(recall.mean()),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "nf_false_alarms": int(cm[0, 1:].sum()),
        "nf_false_alarm_rate": float(cm[0, 1:].sum() / nf_total),
        "fault_missed_as_nf": int(cm[1:, 0].sum()),
    }
    per_class = [
        {"class": CLASS_NAMES[i], "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "support": int(support[i]), "predicted": int(cm[:, i].sum())}
        for i in labels
    ]
    return metrics, per_class, cm

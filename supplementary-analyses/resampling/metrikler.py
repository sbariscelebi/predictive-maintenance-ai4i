"""Test kümesi ölçütleri. Tüm yöntemlerde aynı işlevler kullanılır. Karar kuralı argmax'tır (makale, Tablo 3)."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support)

from nb35_hat import CLASS_NAMES, RNF_CLASS

LABELS = list(range(len(CLASS_NAMES)))


def class_metrics(y_true, y_pred):
    """Sınıf başına precision, recall, F1, destek ve tahmin sayısı."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    out = {}
    for i, name in enumerate(CLASS_NAMES):
        out[f"precision_{name}"] = float(p[i])
        out[f"recall_{name}"] = float(r[i])
        out[f"f1_{name}"] = float(f[i])
        out[f"support_{name}"] = int(s[i])
        out[f"predicted_{name}"] = int(np.sum(y_pred == i))
    return out


def overall_metrics(y_true, y_pred):
    """Genel ölçütler. macro-F1 altı sınıfın düz ortalamasıdır. no_rnf: RNF hariç beş sınıf."""
    no_rnf = [c for c in LABELS if c != RNF_CLASS]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1_no_rnf": float(f1_score(y_true, y_pred, labels=no_rnf, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "nf_false_alarms": int(np.sum((y_true == 0) & (y_pred != 0))),
        "faults_missed_as_nf": int(np.sum((y_true != 0) & (y_pred == 0))),
    }


def evaluate(y_true, proba):
    """Olasılıklardan argmax tahmini ve tüm ölçütler. Karışıklık matrisi düz liste olarak döner."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.argmax(proba, axis=1)
    result = overall_metrics(y_true, y_pred)
    result.update(class_metrics(y_true, y_pred))
    result["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=LABELS).ravel().tolist()
    return result

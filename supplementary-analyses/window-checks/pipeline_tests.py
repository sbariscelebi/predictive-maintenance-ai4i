"""Check window construction, sampling, scaling, and metrics.

Run with python pipeline_tests.py. The model check also runs if TensorFlow is installed."""
import sys
import traceback
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import metrics as dg
import data_pipeline as vh

CSV_CANDIDATES = [Path("../ai4i2020.csv"), Path("ai4i2020.csv"), Path("../../ai4i2020.csv")]
_CACHE = {}


def find_csv():
    for path in CSV_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError("Could not find ai4i2020.csv. Place it in the parent directory.")


def base_and_split():
    if "base" not in _CACHE:
        _CACHE["base"] = vh.prepare_base(find_csv())
        _CACHE["split"] = vh.prepare_split(_CACHE["base"], 0)
    return _CACHE["base"], _CACHE["split"]


def test_windows_manual():
    X = np.arange(24, dtype=float).reshape(12, 2)
    y = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    windows, labels = vh.create_time_windows(X, y, window_size=5, min_samples=5)
    idx0 = np.where(y == 0)[0]
    class0 = windows[labels == 0]
    assert len(class0) == len(idx0) - 5 + 1, "The NF window count must equal the row count minus four."
    assert np.array_equal(class0[0], X[idx0[:5]]), "The first window must use the first consecutive rows of its class."
    assert np.array_equal(class0[2], X[idx0[2:7]]), "The sliding-window stride must be one."
    assert (labels == 1).sum() == 3, "Class 1 has three rows and should yield one window per row."


def test_small_class_repeats_row():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.array([0] * 6 + [1] * 4)
    windows, labels = vh.create_time_windows(X, y)
    small = windows[labels == 1]
    assert len(small) == 4, "A class with too few rows should yield one window per row."
    assert all(np.array_equal(w, np.repeat(w[:1], 5, axis=0)) for w in small), "Each row must be repeated five times."


def test_window_label_is_last_row_of_class():
    y = np.array([2, 2, 2, 2, 2, 2, 2])
    X = np.arange(14, dtype=float).reshape(7, 2)
    windows, labels = vh.create_time_windows(X, y)
    assert len(labels) == 3 and set(labels.tolist()) == {2}


def test_alpha_inverse_frequency():
    y = np.array([0] * 8 + [1] * 4 + [2] * 2 + [3] * 2 + [4] * 2 + [5] * 2)
    alpha = vh.class_alpha(y)
    assert abs(sum(alpha) - 1) < 1e-12, "The alpha weights must sum to one."
    assert abs(alpha[1] / alpha[0] - 2.0) < 1e-12 and abs(alpha[2] / alpha[1] - 2.0) < 1e-12, "Weights must be inversely proportional to class counts."


def test_targets_reached_by_oversamplers():
    base, split = base_and_split()
    for method in ("RUS+ROS", "RUS+SMOTE", "RUS+BorderlineSMOTE"):
        run = vh.prepare_run(base, split, method, 0)
        after = run["rows_after_oversampling"]
        assert after == {0: 3861, 1: 1500, 2: 1500, 3: 1500, 4: 1500, 5: 2000}, f"{method} target counts: {after}"
    adasyn = vh.prepare_run(base, split, "RUS+ADASYN", 0)["rows_after_oversampling"]
    for cls, target in {1: 1500, 2: 1500, 3: 1500, 4: 1500, 5: 2000}.items():
        assert target <= adasyn[cls] <= target + 30, f"ADASYN class {cls}: {adasyn[cls]}"


def test_borderline_fallback_reaches_targets_in_all_splits():
    base, _ = base_and_split()
    for split_seed in range(5):
        split = vh.prepare_split(base, split_seed)
        run = vh.prepare_run(base, split, "RUS+BorderlineSMOTE", 0)
        assert run["rows_after_oversampling"] == {0: 3861, 1: 1500, 2: 1500, 3: 1500, 4: 1500, 5: 2000}, \
            (split_seed, run["rows_after_oversampling"])
    skipped = vh.prepare_run(base, vh.prepare_split(base, 1), "RUS+BorderlineSMOTE_nofb", 0)["rows_after_oversampling"]
    assert skipped[5] == 14, "Borderline-SMOTE skips RNF in split 1."


def test_shuffled_adasyn_has_same_counts_but_different_order():
    base, split = base_and_split()
    a = vh.prepare_run(base, split, "RUS+ADASYN", 0)
    b = vh.prepare_run(base, split, "RUS+ADASYN_shuffled", 0)
    assert a["windows_all"] == b["windows_all"] and np.allclose(a["alpha"], b["alpha"])
    assert not np.array_equal(a["X_train"], b["X_train"])


def test_test_windows_identical_across_methods():
    base, split = base_and_split()
    reference = vh.prepare_run(base, split, "RUS+ADASYN", 0)
    for method in vh.METHODS:
        other = vh.prepare_run(base, split, method, 3)
        assert np.array_equal(reference["X_test"], other["X_test"]) and np.array_equal(reference["y_test"], other["y_test"]), method


def test_split_counts_add_up():
    base, split = base_and_split()
    total = Counter(base["y"].tolist())
    for cls in range(6):
        assert split["train_rows"][cls] + split["test_rows"][cls] == total[cls], f"class {cls}"


def test_scaler_fit_on_train_only():
    base, split = base_and_split()
    assert np.allclose(split["X_train"].min(axis=0), 0) and np.allclose(split["X_train"].max(axis=0), 1), "Training values must be within [0, 1]."


def test_data_prep_is_deterministic():
    base, split = base_and_split()
    a = vh.prepare_run(base, split, "RUS+ADASYN", 5)
    b = vh.prepare_run(base, split, "RUS+ADASYN", 5)
    for key in ("X_train", "y_train", "X_val", "y_val", "X_test"):
        assert np.array_equal(a[key], b[key]), key
    c = vh.prepare_run(base, split, "RUS+ADASYN", 6)
    assert not np.array_equal(a["X_train"], c["X_train"]), "A different seed should produce different sampled data."


def test_equal_loss_alpha():
    base, split = base_and_split()
    run = vh.prepare_run(base, split, "RUS_eqloss", 0)
    assert np.allclose(run["alpha"], [1 / 6] * 6)


def test_metrics_against_hand_calculation():
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 5])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 2, 0, 3, 4, 5, 0])
    metrics, per_class, cm = dg.evaluate_predictions(y_true, y_pred)
    assert cm[0, 1] == 1 and cm[2, 0] == 1 and cm[5, 0] == 1
    assert abs(metrics["accuracy"] - 9 / 12) < 1e-12
    nf_precision, nf_recall = 3 / 5, 3 / 4
    assert abs(per_class[0]["f1"] - 2 * nf_precision * nf_recall / (nf_precision + nf_recall)) < 1e-12
    assert metrics["nf_false_alarms"] == 1 and abs(metrics["nf_false_alarm_rate"] - 0.25) < 1e-12
    assert metrics["fault_missed_as_nf"] == 2


def test_model_parameter_count_and_loss():
    try:
        import transformer_model as mk
    except ImportError:
        return "Skipped because TensorFlow is unavailable."
    import tensorflow as tf
    model = mk.create_transformer_model(5, 10, 6, [1 / 6] * 6, units=32, dropout_rate=0.4, learning_rate=0.001)
    assert model.count_params() == 1472, model.count_params()
    alpha = [0.1, 0.2, 0.3, 0.1, 0.2, 0.1]
    y_true = tf.constant([[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=tf.float32)
    y_pred = tf.constant([[0.7, 0.1, 0.1, 0.05, 0.03, 0.02], [0.1, 0.1, 0.5, 0.1, 0.1, 0.1]], dtype=tf.float32)
    value = float(mk.weighted_cce(alpha)(y_true, y_pred))
    expected = float(np.mean([-np.log(0.7) * 0.1, -np.log(0.5) * 0.3]))
    assert abs(value - expected) < 1e-5, (value, expected)
    pe = mk.PositionalEncoding.positional_encoding(5, 10)
    assert np.allclose(pe[0, 0::2], 0) and np.allclose(pe[0, 1::2], 1), "At position zero, sine must be zero and cosine one."


def run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    lines, passed = [], 0
    for name, fn in tests:
        try:
            note = fn()
            lines.append(f"[PASS] {name}" + (f" ({note})" if note else ""))
            passed += 1
        except Exception:
            lines.append(f"[FAIL] {name}\n{traceback.format_exc()}")
    lines.append(f"\n{passed}/{len(tests)} tests passed")
    return "\n".join(lines), passed == len(tests)


if __name__ == "__main__":
    text, ok = run_all()
    print(text)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "test_results.txt").write_text(text + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)

"""Build summary tables from the saved run records.

    python generate_reports.py
    python generate_reports.py --arch two_layer"""
import argparse
import json
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CLASSES = ("NF", "TWF", "HDF", "PWF", "OSF", "RNF")
PAPER = "RUS+ADASYN"
ORDER = ["RUS+ADASYN", "RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+BorderlineSMOTE", "RUS+BorderlineSMOTE_nofb", "RUS+ROS",
         "RUS", "RUS_eqloss", "Original", "Original_eqloss"]
LABELS = {
    "RUS+ADASYN": "RUS + ADASYN (paper)", "RUS+ADASYN_shuffled": "RUS + ADASYN, rows shuffled (control)", "RUS+SMOTE": "RUS + SMOTE", "RUS+BorderlineSMOTE": "RUS + Borderline-SMOTE (SMOTE fallback)",
    "RUS+BorderlineSMOTE_nofb": "RUS + Borderline-SMOTE (library default, diagnostic)",
    "RUS+ROS": "RUS + random oversampling", "RUS": "RUS only (paper loss)", "RUS_eqloss": "RUS only (equal weights)",
    "Original": "No resampling (paper loss)", "Original_eqloss": "No resampling (equal weights)",
}
MAIN_METRICS = ["accuracy", "weighted_f1", "macro_f1", "macro_f1_no_rnf", "balanced_accuracy", "mcc",
                "nf_false_alarms", "rnf_predicted"]
CLASS_METRICS = [f"f1_{c}" for c in CLASSES]
COMPARE_METRICS = ["macro_f1", "macro_f1_no_rnf", "mcc", "balanced_accuracy", "weighted_f1", "nf_false_alarms",
                   "f1_TWF", "f1_HDF", "f1_PWF", "f1_OSF", "f1_RNF"]
BOOTSTRAP = 10000


def load_runs(results_dir, arch):
    """Combine all run records into a table."""
    rows = []
    for path in sorted((Path(results_dir) / "runs").glob(f"{arch}__*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        row = {"arch": record["arch"], "method": record["method"], "split_seed": record["split_seed"],
               "run_seed": record["run_seed"], "epochs_run": record["training"]["epochs_run"],
               "restored_epoch": record["training"]["restored_epoch"],
               "train_seconds": record["training"]["train_seconds"], "parameters": record["training"]["parameters"],
               "val_macro_f1": record["training"]["val_macro_f1"], "train_windows": record["train_windows"]}
        row.update(record["metrics"])
        for item in record["per_class"]:
            for key in ("precision", "recall", "f1", "support", "predicted"):
                row[f"{key}_{item['class']}"] = item[key]
        row["macro_f1_no_rnf"] = float(np.mean([row[f"f1_{c}"] for c in CLASSES[:5]]))
        row["rnf_predicted"] = row["predicted_RNF"]
        before, after = record["rows_before_oversampling"], record["rows_after_oversampling"]
        row["synthetic_rows"] = int(sum(after.values()) - sum(before.values()))
        rows.append(row)
    if not rows:
        raise SystemExit(f"{arch} has no records. Run run_experiments.py first.")
    return pd.DataFrame(rows)


def mean_sd(frame, metrics):
    """Summarize the mean, standard deviation, and seed count for each condition."""
    result = frame.groupby("method")[metrics].agg(["mean", "std"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    result["n_runs"] = frame.groupby("method").size()
    return result.reindex([m for m in ORDER if m in result.index])


def paired_difference(a, b, rng):
    """Return the mean paired difference, 95% bootstrap interval, win/tie/loss counts, and Wilcoxon p-value."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    boots = rng.choice(diff, size=(BOOTSTRAP, len(diff)), replace=True).mean(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    wins, losses = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
    if np.allclose(diff, 0):
        p_value = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_value = float(wilcoxon(diff, zero_method="wilcox").pvalue)
    return {"mean_diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
            "adasyn_better": wins, "tie": len(diff) - wins - losses, "adasyn_worse": losses, "wilcoxon_p": p_value}


def paired_table(frame):
    """Compare RUS+ADASYN with each alternative using matching splits and seeds."""
    rng = np.random.default_rng(20261206)
    reference = frame[frame.method == PAPER].set_index(["split_seed", "run_seed"])
    rows = []
    for method in [m for m in ORDER if m != PAPER and m in set(frame.method)]:
        other = frame[frame.method == method].set_index(["split_seed", "run_seed"])
        common = reference.index.intersection(other.index)
        if len(common) < 3:
            continue
        for metric in COMPARE_METRICS:
            stats = paired_difference(reference.loc[common, metric], other.loc[common, metric], rng)
            rows.append({"comparison": f"{PAPER} minus {method}", "metric": metric, "n_pairs": len(common), **stats})
    return pd.DataFrame(rows)


def class_table(frame):
    """Summarize class-level precision, recall, and F1 across seeds."""
    rows = []
    for method in [m for m in ORDER if m in set(frame.method)]:
        part = frame[frame.method == method]
        for cls in CLASSES:
            row = {"method": method, "class": cls, "support": int(part[f"support_{cls}"].iloc[0])}
            for key in ("precision", "recall", "f1"):
                row[f"{key}_mean"] = part[f"{key}_{cls}"].mean()
                row[f"{key}_sd"] = part[f"{key}_{cls}"].std()
            rows.append(row)
    return pd.DataFrame(rows)


def single_run_table(frame, split_seed=0, run_seed=0):
    """Return per-class scores for split 0 and seed 0."""
    part = frame[(frame.split_seed == split_seed) & (frame.run_seed == run_seed)]
    rows = []
    for method in [m for m in ORDER if m in set(part.method)]:
        record = part[part.method == method].iloc[0]
        for cls in CLASSES:
            rows.append({"method": method, "class": cls, "precision": record[f"precision_{cls}"],
                         "recall": record[f"recall_{cls}"], "f1": record[f"f1_{cls}"],
                         "support": int(record[f"support_{cls}"])})
        rows.append({"method": method, "class": "macro avg", "precision": np.nan, "recall": record["balanced_accuracy"],
                     "f1": record["macro_f1"], "support": int(sum(record[f"support_{c}"] for c in CLASSES))})
        rows.append({"method": method, "class": "accuracy", "precision": np.nan, "recall": np.nan,
                     "f1": record["accuracy"], "support": int(sum(record[f"support_{c}"] for c in CLASSES))})
    return pd.DataFrame(rows)


def split_table(frame):
    """Summarize macro-F1 and MCC across 80/20 splits at seed 0."""
    part = frame[frame.run_seed == 0]
    rows = []
    for metric in ("macro_f1", "mcc"):
        wide = part.pivot_table(index="method", columns="split_seed", values=metric)
        wide = wide.reindex([m for m in ORDER if m in wide.index])
        wide.columns = [f"split{c}" for c in wide.columns]
        wide["mean"] = wide.mean(axis=1)
        wide["sd"] = wide.drop(columns="mean").std(axis=1)
        wide.insert(0, "metric", metric)
        rows.append(wide.reset_index())
    return pd.concat(rows, ignore_index=True)


def cost_table(frame):
    """Summarize training cost and the number of synthetic rows."""
    table = frame.groupby("method").agg(epochs_mean=("epochs_run", "mean"), seconds_mean=("train_seconds", "mean"),
                                         train_windows=("train_windows", "mean"), synthetic_rows=("synthetic_rows", "mean"),
                                         parameters=("parameters", "first"))
    return table.reindex([m for m in ORDER if m in table.index])


def write_outputs(results_dir, arch, tables):
    prefix = "" if arch == "notebook" else f"{arch}_"
    out = Path(results_dir)
    for name, table in tables.items():
        index = name in ("table_1_primary_split", "table_6_cost")
        table.to_csv(out / f"{prefix}{name}.csv", index=index, float_format="%.6g")
    with pd.ExcelWriter(out / f"{prefix}results_summary.xlsx") as writer:
        for name, table in tables.items():
            index = name in ("table_1_primary_split", "table_6_cost")
            table.to_excel(writer, sheet_name=name[:31], index=index)


def print_headline(frame, paired):
    """Print the summary for the primary split across seeds."""
    summary = mean_sd(frame[frame.split_seed == 0], ["macro_f1", "mcc", "nf_false_alarms", "accuracy"])
    print("\nSplit 0, mean (SD) across seeds:")
    for method, row in summary.iterrows():
        print(f"  {method:22s} n={int(row.n_runs):2d}  macro-F1 {row.macro_f1_mean:.3f} ({row.macro_f1_std:.3f})  "
              f"MCC {row.mcc_mean:.3f} ({row.mcc_std:.3f})  NF false alarms {row.nf_false_alarms_mean:6.1f}  "
              f"accuracy {row.accuracy_mean:.3f}")
    if len(paired):
        print("\nRUS+ADASYN minus each alternative, paired macro-F1:")
        for _, row in paired[paired.metric == "macro_f1"].iterrows():
            print(f"  {row.comparison:48s} difference {row.mean_diff:+.3f}  %95 [{row.ci_low:+.3f}, {row.ci_high:+.3f}]  "
                  f"ADASYN wins/ties/losses {row.adasyn_better}/{row.tie}/{row.adasyn_worse}  Wilcoxon p={row.wilcoxon_p:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--arch", default="notebook")
    args = parser.parse_args()
    frame = load_runs(args.results, args.arch)
    paper_split = frame[frame.split_seed == 0]
    paired = paired_table(paper_split)
    tables = {
        "table_1_primary_split": mean_sd(paper_split, MAIN_METRICS + CLASS_METRICS),
        "table_2_class_f1": class_table(paper_split),
        "table_3_paired_differences": paired,
        "table_4_splits": split_table(frame),
        "table_5_primary_split_seed_0": single_run_table(frame),
        "table_6_cost": cost_table(paper_split),
    }
    write_outputs(args.results, args.arch, tables)
    frame.to_csv(Path(args.results) / (("" if args.arch == "notebook" else f"{args.arch}_") + "all_runs.csv"),
                 index=False, float_format="%.6g")
    print_headline(frame, paired)


if __name__ == "__main__":
    main()

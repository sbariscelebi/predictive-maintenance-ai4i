"""Recompute metrics from saved test probabilities and compare them with the reports.

Run this after run_experiments.py and generate_reports.py. Use the same output
directory that was passed to those commands.

    python audit_results.py --csv ai4i2020.csv --out results
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef

from data_pipeline import METHODS, prepare_base, prepare_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    base = prepare_base(args.csv)
    y_tests = {s: prepare_split(base, s)["y_test"] for s in range(5)}
    runs = pd.concat([pd.read_json(p, lines=True) for p in glob.glob(os.path.join(args.out, "runs", "*.jsonl"))])
    lines, max_err = [], 0.0
    for _, r in runs.iterrows():
        proba = np.load(os.path.join(args.out, "probabilities", f"{r['method']}_b{r['split_seed']}_t{r['run_seed']}.npy"))
        pred = proba.argmax(axis=1)
        y = y_tests[r["split_seed"]]
        f1 = f1_score(y, pred, labels=list(range(6)), average="macro", zero_division=0)
        mcc = matthews_corrcoef(y, pred)
        nf_fa = int(np.sum((y == 0) & (pred != 0)))
        max_err = max(max_err, abs(f1 - r["macro_f1"]), abs(mcc - r["mcc"]), abs(nf_fa - r["nf_false_alarms"]))
    lines.append(f"Run count: {len(runs)} (beklenen {len(METHODS)} x 14 = {len(METHODS) * 14})")
    lines.append(f"Maximum difference between logged and recomputed macro-F1, MCC, and NF false alarms: {max_err:.2e}")
    table = pd.read_csv(os.path.join(args.out, "tables", "A_primary_split_ten_seeds.csv"))
    seeds = runs[(runs["stage"] == "seed") & (runs["split_seed"] == 0)]
    diff = max(abs(seeds[seeds["method"] == m]["macro_f1"].mean() - v)
               for m, v in zip(table["method"], table["macro_f1_mean"]))
    lines.append(f"Maximum difference between the reported mean macro-F1 and the run records: {diff:.2e}")
    complete = all(len(seeds[seeds["method"] == m]) == 10 for m in METHODS)
    lines.append(f"Ten seeds for each method: {"yes" if complete else "NO"}")
    grid_ok = all(len(pd.read_csv(p)) == 36 for p in glob.glob(os.path.join(args.out, "grid", "*.csv")))
    lines.append(f"36 rows per grid: {"yes" if grid_ok else "NO"}")
    for m in METHODS:
        best_path = os.path.join(args.out, "best_parameters", f"{m}.json")
        with open(best_path) as fh:
            best = json.load(fh)
        if best["val_macro_f1"] is not None:
            s0 = seeds[(seeds["method"] == m) & (seeds["run_seed"] == 0)].iloc[0]
            same = np.isclose(s0["val_macro_f1"], best["val_macro_f1"], atol=1e-12)
            lines.append(f"{m}: seed 0 retraining reproduced the grid score: {"yes" if same else "NO"}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "audit.txt"), "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()

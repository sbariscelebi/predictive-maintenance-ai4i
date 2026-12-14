"""Test how replacing a window with a repeated first row affects RNF predictions.

    python test_static_windows.py --csv ai4i2020.csv --methods RUS+ADASYN RUS+SMOTE --seeds 0 1 2"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import run_experiments as cal
import transformer_model as mk
import data_pipeline as vh

RNF = 5


def make_static(windows):
    """Repeat the first row of each window across its five time steps."""
    return np.repeat(windows[:, :1, :], windows.shape[1], axis=1)


def class_rows(method, seed, y_true, pred_original, pred_static):
    rows = []
    for cls, name in enumerate(vh.CLASS_NAMES):
        mask = y_true == cls
        rows.append({
            "method": method, "seed": seed, "class": name, "n": int(mask.sum()),
            "rnf_rate_original": float((pred_original[mask] == RNF).mean()),
            "rnf_rate_static": float((pred_static[mask] == RNF).mean()),
            "correct_original": float((pred_original[mask] == cls).mean()),
            "correct_static": float((pred_static[mask] == cls).mean()),
        })
    return rows


def run_one(base, split, arch, method, seed, results):
    data = vh.prepare_run(base, split, method, seed)
    model, _ = mk.train_model(data, mk.PAPER_PARAMS, seed=seed, arch=arch)
    x_test, y_true = data["X_test"], data["y_test"]
    pred_original = mk.predict_proba(model, x_test)[0].argmax(axis=1)
    pred_static = mk.predict_proba(model, make_static(x_test).astype("float32"))[0].argmax(axis=1)
    stored = Path(results) / "runs" / f"{cal.job_name(arch, method, 0, seed)}.npz"
    same = bool(stored.exists() and np.array_equal(np.load(stored)["y_pred"], pred_original))
    print(f"{method} seed {seed}: predictions match the stored run = {same}", flush=True)
    return class_rows(method, seed, y_true, pred_original, pred_static)


def summarize(results, arch):
    frame = pd.read_csv(Path(results) / f"static_windows_{arch}.csv")
    lines = [f"Static window test ({arch}, split 0, seeds: {sorted(frame.seed.unique())})", "",
             "NF test windows: fraction predicted as RNF",
             f"{"Method":22s} {"original window":>15s} {'static window':>14s}"]
    nf = frame[frame["class"] == "NF"].groupby("method")[["rnf_rate_original", "rnf_rate_static"]].mean()
    for method, r in nf.iterrows():
        lines.append(f"{method:22s} {100 * r.rnf_rate_original:14.1f}% {100 * r.rnf_rate_static:13.1f}%")
    lines += ["", "Fault classes: correct classification rates for original and static windows"]
    for name in ["TWF", "HDF", "PWF", "OSF"]:
        part = frame[frame["class"] == name].groupby("method")[["correct_original", "correct_static"]].mean()
        text = "  ".join(f"{m.replace('RUS+', ''):s} {100 * r.correct_original:.0f}%->{100 * r.correct_static:.0f}%" for m, r in part.iterrows())
        lines.append(f"  {name:4s} {text}")
    lines += ["", "RNF test windows consist of repeated rows. Fraction predicted as RNF:"]
    rn = frame[frame["class"] == "RNF"].groupby("method")["rnf_rate_original"].mean()
    lines.append("  " + "  ".join(f"{m.replace('RUS+', '')} {100 * v:.0f}%" for m, v in rn.items()))
    text = "\n".join(lines)
    print(text)
    (Path(results) / f"static_windows_{arch}.txt").write_text(text + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv")
    parser.add_argument("--results", default="results")
    parser.add_argument("--arch", default="notebook")
    parser.add_argument("--methods", nargs="+", default=["RUS+ADASYN", "RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+ROS"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--summarize", action="store_true", help="Summarize previously generated CSV files")
    parser.add_argument("--tag", default="", help="Add a suffix to distinguish CSV shards from parallel runs")
    args = parser.parse_args()
    if args.summarize:
        parts = sorted(Path(args.results).glob(f"static_windows_{args.arch}_part*.csv"))
        merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        merged.to_csv(Path(args.results) / f"static_windows_{args.arch}.csv", index=False)
        summarize(args.results, args.arch)
        return
    mk.configure_runtime(threads=1, deterministic=True)
    base = vh.prepare_base(args.csv)
    split = vh.prepare_split(base, 0)
    rows = []
    for method in args.methods:
        for seed in args.seeds:
            rows += run_one(base, split, args.arch, method, seed, args.results)
    out = Path(args.results) / f"static_windows_{args.arch}_part{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()

"""Retrain one stored run and compare its probabilities with the saved values.

Run run_experiments.py first with the same architecture, method, split, and
training seed. Pass --results if the original run used a custom output directory.

    python check_reproducibility.py --csv ai4i2020.csv --method RUS+ADASYN --split-seed 0 --run-seed 3
"""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import run_experiments as cal
import transformer_model as mk
import data_pipeline as vh


def stored_probabilities(results, arch, method, split_seed, run_seed):
    name = cal.job_name(arch, method, split_seed, run_seed)
    path = Path(results) / "runs" / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"No saved run: {path}")
    return name, np.load(path)["proba"]


def rerun_probabilities(csv_path, arch, method, split_seed, run_seed):
    base = vh.prepare_base(csv_path)
    split = vh.prepare_split(base, split_seed)
    data = vh.prepare_run(base, split, method, run_seed)
    model, _ = mk.train_model(data, mk.PAPER_PARAMS, seed=run_seed, arch=arch)
    proba, _ = mk.predict_proba(model, data["X_test"])
    return proba.astype("float32")


def compare(stored, fresh):
    difference = np.abs(stored.astype("float64") - fresh.astype("float64"))
    return {"max_abs_diff": float(difference.max()), "same_bits": bool(np.array_equal(stored, fresh)),
            "same_labels": bool(np.array_equal(stored.argmax(axis=1), fresh.argmax(axis=1)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--arch", default="notebook")
    parser.add_argument("--method", default="RUS+ADASYN")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--run-seed", type=int, default=0)
    args = parser.parse_args()
    mk.configure_runtime(threads=1, deterministic=True)
    name, stored = stored_probabilities(args.results, args.arch, args.method, args.split_seed, args.run_seed)
    fresh = rerun_probabilities(args.csv, args.arch, args.method, args.split_seed, args.run_seed)
    result = compare(stored, fresh)
    text = (f"Run: {name}\nMaximum absolute probability difference: {result['max_abs_diff']:.3g}\n"
            f"Bitwise identical (float32): {result['same_bits']}\nPredicted classes match: {result['same_labels']}\n")
    print(text)
    out = Path(args.results) / f"reproducibility_{name}.txt"
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

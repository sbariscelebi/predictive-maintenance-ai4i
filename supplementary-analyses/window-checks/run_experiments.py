"""Run the resampling comparison on the notebook pipeline.

    python run_experiments.py --csv ai4i2020.csv --split-seeds 0 --run-seeds 0 1 2 3 4 5 6 7 8 9

Use --grid to rerun the full hyperparameter search and --shard to split the workload."""
import argparse
import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import metrics as dg
import transformer_model as mk
import data_pipeline as vh


def job_name(arch, method, split_seed, run_seed):
    """Build a run identifier from the architecture, method, split, and seed."""
    return f"{arch}__{method.replace('+', '_')}__s{split_seed}__r{run_seed}"


def environment_record(csv_path, threads):
    """Save package versions and dataset metadata for reproducibility."""
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "unavailable"
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "tensorflow": version("tensorflow-cpu") if version("tensorflow-cpu") != "unavailable" else version("tensorflow"),
        "keras": version("keras"), "numpy": version("numpy"), "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"), "imbalanced-learn": version("imbalanced-learn"),
        "csv_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(), "threads": threads,
        "not": "CPU with deterministic operations. GPU runs may produce different values.",
    }


def run_job(base, split, method, split_seed, run_seed, params, out_dir, arch, grid):
    """Train one run, evaluate it on the test windows, and save the outputs."""
    data = vh.prepare_run(base, split, method, run_seed)
    if grid:
        model, chosen, grid_rows = mk.grid_search(data, run_seed, arch=arch)
        info = next(row for row in grid_rows if all(row[k] == chosen[k] for k in chosen))
    else:
        model, info = mk.train_model(data, params, seed=run_seed, arch=arch)
        chosen, grid_rows = dict(params), None
    proba, predict_seconds = mk.predict_proba(model, data["X_test"])
    pred = proba.argmax(axis=1)
    metrics, per_class, cm = dg.evaluate_predictions(data["y_test"], pred)
    name = job_name(arch + ("-grid" if grid else ""), method, split_seed, run_seed)
    record = {
        "name": name, "arch": arch, "grid_search": bool(grid), "method": method,
        "split_seed": split_seed, "run_seed": run_seed, "params": chosen, "training": info,
        "predict_seconds": predict_seconds, "metrics": metrics, "per_class": per_class,
        "confusion_matrix": cm.tolist(), "alpha": data["alpha"],
        "rows_before_oversampling": data["rows_before_oversampling"],
        "rows_after_oversampling": data["rows_after_oversampling"],
        "windows_all": data["windows_all"], "windows_test": data["windows_test"],
        "train_windows": int(len(data["y_train"])), "val_windows": int(len(data["y_val"])),
    }
    if grid_rows is not None:
        record["grid_results"] = grid_rows
    np.savez_compressed(out_dir / f"{name}.npz", y_true=data["y_test"], y_pred=pred, proba=proba.astype("float32"))
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="Path to ai4i2020.csv")
    parser.add_argument("--out", default="results", help="Output directory")
    parser.add_argument("--arch", default="notebook", choices=["notebook", "two_layer"])
    parser.add_argument("--methods", nargs="+", default=list(vh.METHODS), choices=list(vh.METHODS))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--run-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--grid", action="store_true", help="Run the 36-setting hyperparameter search")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--shard", default="0/1", help="k/n: run shard k of n from the experiment list")
    return parser.parse_args()


def main():
    args = parse_args()
    mk.configure_runtime(threads=args.threads, deterministic=True)
    out_dir = Path(args.out) / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    env_path = Path(args.out) / "environment.json"
    if not env_path.exists():
        env_path.write_text(json.dumps(environment_record(args.csv, args.threads), indent=1, ensure_ascii=False),
                            encoding="utf-8")
    shard_index, shard_count = (int(v) for v in args.shard.split("/"))
    base = vh.prepare_base(args.csv)
    if base["rf_selected"] != vh.PAPER_FEATURES:
        print("Warning: Random Forest selected a different feature list. Using the notebook list:", base["rf_selected"])
    jobs = [(s, r, m) for s in args.split_seeds for r in args.run_seeds for m in args.methods]
    jobs = jobs[shard_index::shard_count]
    splits = {}
    for number, (split_seed, run_seed, method) in enumerate(jobs, start=1):
        arch_tag = args.arch + ("-grid" if args.grid else "")
        name = job_name(arch_tag, method, split_seed, run_seed)
        if (out_dir / f"{name}.json").exists():
            print(f"[{number}/{len(jobs)}] skipped (already exists): {name}", flush=True)
            continue
        if split_seed not in splits:
            splits[split_seed] = vh.prepare_split(base, split_seed)
        start = time.time()
        record = run_job(base, splits[split_seed], method, split_seed, run_seed, mk.PAPER_PARAMS, out_dir,
                         args.arch, args.grid)
        metrics = record["metrics"]
        print(f"[{number}/{len(jobs)}] {name}  {time.time() - start:5.0f} sn  epoch={record['training']['epochs_run']}"
              f"  macroF1={metrics['macro_f1']:.3f}  acc={metrics['accuracy']:.3f}  NF false alarms={metrics['nf_false_alarms']}",
              flush=True)


if __name__ == "__main__":
    main()

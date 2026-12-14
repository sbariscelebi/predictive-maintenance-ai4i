"""Benchmark inference after training with one process and no competing jobs.

Load each method's primary-split, seed 0 weights and run the configured timing rounds.

    python benchmark_inference.py --csv ai4i2020.csv --out results"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd

import transformer_model as M
from data_pipeline import METHODS, prepare_base, prepare_split


def cpu_name():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def load_model(method, out, alpha_dummy):
    """Build the model from the selected parameters and load its seed 0 weights."""
    with open(os.path.join(out, "best_parameters", f"{method}.json")) as fh:
        params = json.load(fh)["best_params"]
    data = {"X_train": np.zeros((1, 5, 10), dtype="float32"), "alpha": alpha_dummy}
    model = M.build_model(data, params)
    model.load_weights(os.path.join(out, "models", f"{method}_b0_t0.weights.h5"))
    return model, params


def time_test_set(model, X_test, repeats=20):
    """Time model.predict after warm-up and return the median and interquartile range."""
    model.predict(X_test, verbose=0)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X_test, verbose=0)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), float(np.percentile(times, 25)), float(np.percentile(times, 75))


def time_single_window(model, x_one, repeats=500):
    """Measure median single-window latency in milliseconds after warm-up."""
    for _ in range(20):
        model.predict_on_batch(x_one)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_on_batch(x_one)
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000), float(np.percentile(times, 25) * 1000), float(np.percentile(times, 75) * 1000)


def summarize_rounds(raw, n_windows, threads):
    """Cycle through all methods in each round and report the medians."""
    rows = []
    for method, d in raw.groupby("method", sort=False):
        rows.append({"method": method, "units": int(d["units"].iloc[0]), "parameters": int(d["parameters"].iloc[0]),
                     "test_windows": n_windows, "rounds": len(d),
                     "test_set_s": d["test_set_s"].median(), "test_set_s_min": d["test_set_s"].min(),
                     "test_set_s_max": d["test_set_s"].max(),
                     "per_window_ms": d["test_set_s"].median() / n_windows * 1000,
                     "single_window_ms": d["single_window_ms"].median(),
                     "single_window_ms_min": d["single_window_ms"].min(),
                     "single_window_ms_max": d["single_window_ms"].max(), "threads": threads})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="results")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    M.configure_runtime(args.threads)
    M.STEPS_PER_EXECUTION = 1
    split = prepare_split(prepare_base(args.csv), 0)
    X_test = split["X_test"]
    methods = [m for m in METHODS if os.path.exists(os.path.join(args.out, "models", f"{m}_b0_t0.weights.h5"))]
    models = {m: load_model(m, args.out, [1.0 / 6] * 6) for m in methods}
    raw = []
    for round_id in range(args.rounds):
        for method in methods:
            model, params = models[method]
            t_med, t_q1, t_q3 = time_test_set(model, X_test)
            s_med, s_q1, s_q3 = time_single_window(model, X_test[:1])
            raw.append({"round": round_id, "method": method, "units": params["units"],
                        "parameters": int(model.count_params()), "test_set_s": t_med, "single_window_ms": s_med})
            print(f"[round {round_id}] [{method}] units={params['units']} test set {t_med:.3f}s, "
                  f"single window {s_med:.2f} ms", flush=True)
    raw = pd.DataFrame(raw)
    raw.to_csv(os.path.join(args.out, f"inference_timing_rounds_{args.threads}_threads.csv"), index=False)
    table = summarize_rounds(raw, len(X_test), args.threads)
    table.to_csv(os.path.join(args.out, f"inference_timing_{args.threads}_threads.csv"), index=False)
    with open(os.path.join(args.out, f"inference_environment_{args.threads}_threads.json"), "w") as fh:
        json.dump({"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "threads": args.threads,
                   "tensorflow": M.tf.__version__, "python": platform.python_version(),
                   "note": "Inference was benchmarked on CPU in one process after training."}, fh, indent=1)


if __name__ == "__main__":
    main()

"""Tahmin süresi ölçümü. Tüm eğitimler bittikten sonra, başka iş çalışmazken tek süreçte çalıştırılır.

Her yöntem için ana bölmenin tohum 0 modeli (seçilen parametrelerle) yüklenir. Ölçümler:
  test_set_s        : model.predict(X_test) süresi, 1.980 test penceresi, varsayılan batch (32).
                      Not defterindeki "Tahmin süresi" ile aynı çağrı. Bir ısınma çağrısından sonra 20 tekrarın medyanı.
  per_window_ms     : test_set_s / pencere sayısı x 1000.
  single_window_ms  : tek pencere (1 x 5 x 10) için predict_on_batch süresi. Isınmadan sonra 500 çağrının medyanı.
Ölçüm 3 tur yapılır. Her tur tüm yöntemleri sırayla dolaşır. Tabloda turların medyanı, en küçük ve en büyük değeri
yer alır (tahmin_sureleri_1is.csv). Tur değerleri tahmin_sureleri_turlar_1is.csv dosyasındadır.
Tahmin için steps_per_execution = 1 kullanılır (not defterinin varsayılanı).
Model mimarisi tüm yöntemlerde aynıdır. Süre farkı yalnız seçilen gizli boyuttan (units) gelir.

Kullanım: python zamanla.py --csv ai4i2020.csv --out sonuclar --threads 1
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd

import nb35_model as M
from nb35_hat import METHODS, prepare_base, prepare_split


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
    """Seçilen parametrelerle modeli kurar ve tohum 0 ağırlıklarını yükler."""
    with open(os.path.join(out, "en_iyi", f"{method}.json")) as fh:
        params = json.load(fh)["best_params"]
    data = {"X_train": np.zeros((1, 5, 10), dtype="float32"), "alpha": alpha_dummy}
    model = M.build_model(data, params)
    model.load_weights(os.path.join(out, "modeller", f"{method}_b0_t0.weights.h5"))
    return model, params


def time_test_set(model, X_test, repeats=20):
    """Not defterindeki çağrı: model.predict(X_test). Isınmadan sonra tekrarların medyanı ve çeyrekler arası aralık."""
    model.predict(X_test, verbose=0)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X_test, verbose=0)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), float(np.percentile(times, 25)), float(np.percentile(times, 75))


def time_single_window(model, x_one, repeats=500):
    """Tek pencere gecikmesi: predict_on_batch. Isınmadan sonra medyan (ms)."""
    for _ in range(20):
        model.predict_on_batch(x_one)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_on_batch(x_one)
        times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000), float(np.percentile(times, 25) * 1000), float(np.percentile(times, 75) * 1000)


def summarize_rounds(raw, n_windows, threads):
    """Turların medyanı. Her tur yöntemleri sırayla dolaşır, böylece zamanla oluşan kayma yöntemlere eşit dağılır."""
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
    parser.add_argument("--out", default="sonuclar")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    M.configure_runtime(args.threads)
    M.STEPS_PER_EXECUTION = 1
    split = prepare_split(prepare_base(args.csv), 0)
    X_test = split["X_test"]
    methods = [m for m in METHODS if os.path.exists(os.path.join(args.out, "modeller", f"{m}_b0_t0.weights.h5"))]
    models = {m: load_model(m, args.out, [1.0 / 6] * 6) for m in methods}
    raw = []
    for round_id in range(args.rounds):
        for method in methods:
            model, params = models[method]
            t_med, t_q1, t_q3 = time_test_set(model, X_test)
            s_med, s_q1, s_q3 = time_single_window(model, X_test[:1])
            raw.append({"round": round_id, "method": method, "units": params["units"],
                        "parameters": int(model.count_params()), "test_set_s": t_med, "single_window_ms": s_med})
            print(f"[tur {round_id}] [{method}] units={params['units']} test kümesi {t_med:.3f}s, "
                  f"tek pencere {s_med:.2f} ms", flush=True)
    raw = pd.DataFrame(raw)
    raw.to_csv(os.path.join(args.out, f"tahmin_sureleri_turlar_{args.threads}is.csv"), index=False)
    table = summarize_rounds(raw, len(X_test), args.threads)
    table.to_csv(os.path.join(args.out, f"tahmin_sureleri_{args.threads}is.csv"), index=False)
    with open(os.path.join(args.out, f"tahmin_ortami_{args.threads}is.json"), "w") as fh:
        json.dump({"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "threads": args.threads,
                   "tensorflow": M.tf.__version__, "python": platform.python_version(),
                   "not": "Tahmin ölçümü eğitimler bittikten sonra tek süreçte yapıldı. GPU yok."}, fh, indent=1)


if __name__ == "__main__":
    main()

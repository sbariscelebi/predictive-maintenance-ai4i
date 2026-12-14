"""Tekrar üretilebilirlik testi: kayıtlı bir koşuyu yeni bir süreçte baştan eğitir ve olasılıkları karşılaştırır.

Kullanım (bu klasörden):
  python yeniden_uretim_testi.py --csv ai4i2020.csv
  python yeniden_uretim_testi.py --csv ai4i2020.csv --method RUS+ADASYN --split-seed 0 --run-seed 3

Aynı ortamda (CPU, tek iş parçacığı, belirleyici işlemler) olasılıkların bit düzeyinde aynı çıkması beklenir.
Çıktı: sonuclar/yeniden_uretim.txt
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import calistir as cal
import model_keras as mk
import veri_hatti as vh


def stored_probabilities(results, arch, method, split_seed, run_seed):
    name = cal.job_name(arch, method, split_seed, run_seed)
    path = Path(results) / "kosular" / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Kayıtlı koşu yok: {path}")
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
    parser.add_argument("--results", default="sonuclar")
    parser.add_argument("--arch", default="notebook")
    parser.add_argument("--method", default="RUS+ADASYN")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--run-seed", type=int, default=0)
    args = parser.parse_args()
    mk.configure_runtime(threads=1, deterministic=True)
    name, stored = stored_probabilities(args.results, args.arch, args.method, args.split_seed, args.run_seed)
    fresh = rerun_probabilities(args.csv, args.arch, args.method, args.split_seed, args.run_seed)
    result = compare(stored, fresh)
    text = (f"Koşu: {name}\nEn büyük mutlak olasılık farkı: {result['max_abs_diff']:.3g}\n"
            f"Bit düzeyinde aynı (float32): {result['same_bits']}\nTahmin edilen sınıflar aynı: {result['same_labels']}\n")
    print(text)
    out = Path(args.results) / f"yeniden_uretim_{name}.txt"
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

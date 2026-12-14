"""Karşılaştırma sürücüsü: makalenin hattında yalnız örnekleyici değişir.

Örnekler (bu klasörden):
  python calistir.py --csv ai4i2020.csv --split-seeds 0 --run-seeds 0 1 2 3 4 5 6 7 8 9
  python calistir.py --csv ai4i2020.csv --split-seeds 1 2 3 4 --run-seeds 0
  python calistir.py --csv ai4i2020.csv --arch two_layer --split-seeds 0 --run-seeds 0 1 2

İki işlemle paralel çalıştırmak için aynı komuta --shard 0/2 ve --shard 1/2 ekleyin.
Her koşul sonuclar/kosular/ altına bir .json ve bir .npz yazar. Var olan koşullar atlanır, bu yüzden yarım kalan iş devam eder.

split-seed : %80/%20 bölmenin tohumu. Makale değeri 0'dır.
run-seed   : bölmeden sonraki her şeyin tohumu (NF azaltma, örnekleyici, doğrulama bölmesi, model). Makale değeri 0'dır.
"""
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

import degerlendirme as dg
import model_keras as mk
import veri_hatti as vh


def job_name(arch, method, split_seed, run_seed):
    """Koşul dosya adı. Örnek: notebook__RUS_ADASYN__s0__r0"""
    return f"{arch}__{method.replace('+', '_')}__s{split_seed}__r{run_seed}"


def environment_record(csv_path, threads):
    """Sürümler ve veri özeti. Tekrarlanabilirlik için ortam.json dosyasına yazılır."""
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "yok"
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "tensorflow": version("tensorflow-cpu") if version("tensorflow-cpu") != "yok" else version("tensorflow"),
        "keras": version("keras"), "numpy": version("numpy"), "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"), "imbalanced-learn": version("imbalanced-learn"),
        "csv_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(), "threads": threads,
        "not": "CPU, belirleyici işlemler açık. Kaggle P100 ile bit düzeyinde aynı sayılar beklenmez.",
    }


def run_job(base, split, method, split_seed, run_seed, params, out_dir, arch, grid):
    """Bir koşulu eğitir, test pencerelerinde değerlendirir ve kaydeder."""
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
    parser.add_argument("--csv", required=True, help="ai4i2020.csv yolu")
    parser.add_argument("--out", default="sonuclar", help="çıktı klasörü")
    parser.add_argument("--arch", default="notebook", choices=["notebook", "two_layer"])
    parser.add_argument("--methods", nargs="+", default=list(vh.METHODS), choices=list(vh.METHODS))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--run-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--grid", action="store_true", help="36 yapılandırmalı ızgara araması (makale düzeni)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--shard", default="0/1", help="k/n: koşul listesinin k. parçası")
    return parser.parse_args()


def main():
    args = parse_args()
    mk.configure_runtime(threads=args.threads, deterministic=True)
    out_dir = Path(args.out) / "kosular"
    out_dir.mkdir(parents=True, exist_ok=True)
    env_path = Path(args.out) / "ortam.json"
    if not env_path.exists():
        env_path.write_text(json.dumps(environment_record(args.csv, args.threads), indent=1, ensure_ascii=False),
                            encoding="utf-8")
    shard_index, shard_count = (int(v) for v in args.shard.split("/"))
    base = vh.prepare_base(args.csv)
    if base["rf_selected"] != vh.PAPER_FEATURES:
        print("UYARI: RF seçimi makale listesinden farklı. Makale listesi kullanılıyor:", base["rf_selected"])
    jobs = [(s, r, m) for s in args.split_seeds for r in args.run_seeds for m in args.methods]
    jobs = jobs[shard_index::shard_count]
    splits = {}
    for number, (split_seed, run_seed, method) in enumerate(jobs, start=1):
        arch_tag = args.arch + ("-grid" if args.grid else "")
        name = job_name(arch_tag, method, split_seed, run_seed)
        if (out_dir / f"{name}.json").exists():
            print(f"[{number}/{len(jobs)}] atlandı (var): {name}", flush=True)
            continue
        if split_seed not in splits:
            splits[split_seed] = vh.prepare_split(base, split_seed)
        start = time.time()
        record = run_job(base, splits[split_seed], method, split_seed, run_seed, mk.PAPER_PARAMS, out_dir,
                         args.arch, args.grid)
        metrics = record["metrics"]
        print(f"[{number}/{len(jobs)}] {name}  {time.time() - start:5.0f} sn  epoch={record['training']['epochs_run']}"
              f"  macroF1={metrics['macro_f1']:.3f}  acc={metrics['accuracy']:.3f}  NF yanlış alarm={metrics['nf_false_alarms']}",
              flush=True)


if __name__ == "__main__":
    main()

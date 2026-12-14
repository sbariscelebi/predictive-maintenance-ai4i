"""Karşılaştırma koşuları. Her yöntem için sıra: ızgara (bölme 0, tohum 0) -> 10 tohum -> 4 ek bölme.

Kullanım:
  python calistir.py --csv ai4i2020.csv --out sonuclar --methods RUS+ADASYN RUS+SMOTE
Yarıda kalırsa aynı komutla yeniden başlatılır. Biten ızgara satırları ve koşular atlanır.

Çıktılar (sonuclar/ altında):
  izgara/<yöntem>.csv            36 yapılandırmanın doğrulama macro-F1 değeri ve eğitim süresi
  en_iyi/<yöntem>.json           doğrulama macro-F1'e göre seçilen parametreler
  kosular/<yöntem>.jsonl         her test değerlendirmesi (aşama, bölme, tohum, ölçütler, süreler)
  olasiliklar/<yöntem>_b<bölme>_t<tohum>.npy   test olasılıkları
  modeller/<yöntem>_b0_t0.weights.h5          ana bölme, tohum 0 modeli (tahmin süresi ölçümü için)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import nb35_model as M
from metrikler import evaluate
from nb35_hat import METHODS, prepare_base, prepare_run, prepare_split

GRID_KEYS = ["units", "dropout_rate", "learning_rate", "batch_size"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="sonuclar")
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--extra_splits", nargs="*", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def ensure_dirs(out):
    for sub in ["izgara", "en_iyi", "kosular", "olasiliklar", "modeller"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)


def grid_path(out, method):
    return os.path.join(out, "izgara", f"{method}.csv")


def load_grid_rows(out, method):
    path = grid_path(out, method)
    return pd.read_csv(path).to_dict("records") if os.path.exists(path) else []


def grid_order():
    """Not defterindeki döngü sırası."""
    g = M.PARAM_GRID
    return [{"units": u, "dropout_rate": d, "learning_rate": lr, "batch_size": b}
            for u in g["units"] for d in g["dropout_rate"] for lr in g["learning_rate"] for b in g["batch_size"]]


def same_params(row, params):
    return all(np.isclose(float(row[k]), float(params[k])) for k in GRID_KEYS)


def select_best(rows):
    """Not defterinin seçim kuralı: ızgara sırasında kesin olarak daha yüksek doğrulama macro-F1."""
    best_score, best = 0.0, None
    for params in grid_order():
        row = next(r for r in rows if same_params(r, params))
        if row["val_macro_f1"] > best_score:
            best_score, best = row["val_macro_f1"], params
    return best, best_score


def write_fixed_params(method, out):
    """Izgara aranmayan koşul (Tablo 2 ayarı): parametreler sabit yazılır."""
    best = dict(METHODS[method]["fixed_params"])
    with open(os.path.join(out, "en_iyi", f"{method}.json"), "w") as fh:
        json.dump({"method": method, "best_params": best, "val_macro_f1": None,
                   "grid_total_train_seconds": None, "note": "Izgara yok. Makalenin Tablo 2 ayarı."}, fh, indent=1)
    return best, float("nan")


def run_grid(base, split0, method, out):
    """36 yapılandırma, bölme 0, tohum 0. Biten satırlar atlanır. Döndürür: en iyi parametreler."""
    if "fixed_params" in METHODS[method]:
        return write_fixed_params(method, out)
    rows = load_grid_rows(out, method)
    data = prepare_run(base, split0, method, run_seed=0)
    for params in grid_order():
        if any(same_params(r, params) for r in rows):
            continue
        _, info = M.train_one(data, params, seed=0)
        rows.append({**params, **info})
        pd.DataFrame(rows).to_csv(grid_path(out, method), index=False)
        print(f"[{method}] ızgara {len(rows)}/36 {params} val_macro_f1={info['val_macro_f1']:.4f} "
              f"süre={info['train_seconds']:.1f}s", flush=True)
    best, score = select_best(rows)
    with open(os.path.join(out, "en_iyi", f"{method}.json"), "w") as fh:
        json.dump({"method": method, "best_params": best, "val_macro_f1": score,
                   "grid_total_train_seconds": float(sum(r["train_seconds"] for r in rows))}, fh, indent=1)
    return best, score


def done_runs(out, method):
    path = os.path.join(out, "kosular", f"{method}.jsonl")
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {(r["stage"], r["split_seed"], r["run_seed"]) for r in map(json.loads, fh)}


def evaluate_run(base, split, method, params, split_seed, run_seed, stage, out, save_model=False):
    """Bir koşuyu eğitir, test kümesinde değerlendirir ve kaydeder."""
    data = prepare_run(base, split, method, run_seed)
    model, info = M.train_one(data, params, run_seed)
    proba, predict_seconds = M.predict_test(model, data["X_test"])
    tag = f"{method}_b{split_seed}_t{run_seed}"
    np.save(os.path.join(out, "olasiliklar", f"{tag}.npy"), proba.astype("float32"))
    if save_model:
        model.save_weights(os.path.join(out, "modeller", f"{tag}.weights.h5"))
    record = {"method": method, "stage": stage, "split_seed": split_seed, "run_seed": run_seed, **params, **info,
              "predict_seconds_parallel": float(predict_seconds), "test_windows": int(len(data["y_test"])),
              **{k: v for k, v in data["info"].items()}, **evaluate(data["y_test"], proba)}
    with open(os.path.join(out, "kosular", f"{method}.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"[{method}] {stage} bölme={split_seed} tohum={run_seed} macro_f1={record['macro_f1']:.4f} "
          f"mcc={record['mcc']:.3f} NF yanlış alarm={record['nf_false_alarms']} val={info['val_macro_f1']:.4f}",
          flush=True)
    return record


def run_method(base, splits, method, args):
    """Bir yöntemin tüm aşamaları."""
    best, score = run_grid(base, splits[0], method, args.out)
    print(f"[{method}] en iyi {best} (doğrulama macro-F1 {score:.4f})", flush=True)
    finished = done_runs(args.out, method)
    for seed in range(args.seeds):
        if ("seed", 0, seed) not in finished:
            evaluate_run(base, splits[0], method, best, 0, seed, "seed", args.out, save_model=(seed == 0))
    for split_seed in args.extra_splits:
        if ("split", split_seed, 0) not in finished:
            evaluate_run(base, splits[split_seed], method, best, split_seed, 0, "split", args.out)


def main():
    args = parse_args()
    M.configure_runtime(args.threads)
    ensure_dirs(args.out)
    base = prepare_base(args.csv)
    if base["rf_selected"] != base["features"]:
        raise RuntimeError(f"RF seçimi not defterinden farklı: {base['rf_selected']}")
    splits = {s: prepare_split(base, s) for s in [0] + list(args.extra_splits)}
    for method in args.methods:
        run_method(base, splits, method, args)
    print("BİTTİ", flush=True)


if __name__ == "__main__":
    main()

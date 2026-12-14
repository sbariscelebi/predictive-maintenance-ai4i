"""Koşu kayıtlarından tabloları üretir.

Kullanım (bu klasörden):
  python raporla.py                  # sonuclar/kosular okunur, sonuclar/*.csv ve sonuclar_ozet.xlsx yazılır
  python raporla.py --arch two_layer # iki katmanlı duyarlılık modeli için aynı tablolar

Tablolar (arch=notebook için; diğer mimaride dosya adının başına arch eklenir):
  tablo1_makale_bolmesi.csv    Bölme 0 (makale bölmesi), tohumlar boyunca ortalama ve SD
  tablo2_sinif_f1.csv          Sınıf bazında precision, recall, F1 (bölme 0, tohum ortalaması)
  tablo3_eslesmis_farklar.csv  RUS+ADASYN eksi diğer koşul, aynı tohumda eşleşmiş fark, bootstrap %95 aralık, Wilcoxon p
  tablo4_bolmeler.csv          Beş farklı 80/20 bölmede macro-F1 ve MCC (tohum 0)
  tablo5_tohum0_makale_kosusu.csv  Makale tohumu (bölme 0, tohum 0): tüm koşulların sınıf tablosu
  tablo6_maliyet.csv           Epoch, süre, sentetik örnek sayısı
"""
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
    """Tüm koşu kayıtlarını tek tabloya toplar."""
    rows = []
    for path in sorted((Path(results_dir) / "kosular").glob(f"{arch}__*.json")):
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
        raise SystemExit(f"{arch} için kayıt yok: önce calistir.py çalıştırın.")
    return pd.DataFrame(rows)


def mean_sd(frame, metrics):
    """Koşul başına ortalama, SD ve tohum sayısı."""
    result = frame.groupby("method")[metrics].agg(["mean", "std"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    result["n_runs"] = frame.groupby("method").size()
    return result.reindex([m for m in ORDER if m in result.index])


def paired_difference(a, b, rng):
    """a eksi b: ortalama fark, bootstrap %95 aralığı, kazanç/eşit/kayıp sayısı, Wilcoxon p."""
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
    """RUS+ADASYN eksi her diğer koşul. Eşleşme: aynı bölme ve aynı tohum."""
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
    """Sınıf bazında precision, recall ve F1: tohum ortalaması ve SD."""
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
    """Makale koşulunun (bölme 0, tohum 0) sınıf tablosu. Tablo 3'e benzer biçim."""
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
    """Farklı 80/20 bölmeler (tohum 0): her bölmede macro-F1 ve MCC, bölmeler arası ortalama ve SD."""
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
    """Eğitim maliyeti ve üretilen sentetik satır sayısı."""
    table = frame.groupby("method").agg(epochs_mean=("epochs_run", "mean"), seconds_mean=("train_seconds", "mean"),
                                         train_windows=("train_windows", "mean"), synthetic_rows=("synthetic_rows", "mean"),
                                         parameters=("parameters", "first"))
    return table.reindex([m for m in ORDER if m in table.index])


def write_outputs(results_dir, arch, tables):
    prefix = "" if arch == "notebook" else f"{arch}_"
    out = Path(results_dir)
    for name, table in tables.items():
        index = name in ("tablo1_makale_bolmesi", "tablo6_maliyet")
        table.to_csv(out / f"{prefix}{name}.csv", index=index, float_format="%.6g")
    with pd.ExcelWriter(out / f"{prefix}sonuclar_ozet.xlsx") as writer:
        for name, table in tables.items():
            index = name in ("tablo1_makale_bolmesi", "tablo6_maliyet")
            table.to_excel(writer, sheet_name=name[:31], index=index)


def print_headline(frame, paired):
    """Terminale kısa özet: makale bölmesi, tohum ortalaması."""
    summary = mean_sd(frame[frame.split_seed == 0], ["macro_f1", "mcc", "nf_false_alarms", "accuracy"])
    print("\nBölme 0 (makale bölmesi), tohumlar boyunca ortalama (SD):")
    for method, row in summary.iterrows():
        print(f"  {method:22s} n={int(row.n_runs):2d}  macro-F1 {row.macro_f1_mean:.3f} ({row.macro_f1_std:.3f})  "
              f"MCC {row.mcc_mean:.3f} ({row.mcc_std:.3f})  NF yanlış alarm {row.nf_false_alarms_mean:6.1f}  "
              f"doğruluk {row.accuracy_mean:.3f}")
    if len(paired):
        print("\nRUS+ADASYN eksi diğer, macro-F1 (eşleşmiş):")
        for _, row in paired[paired.metric == "macro_f1"].iterrows():
            print(f"  {row.comparison:48s} fark {row.mean_diff:+.3f}  %95 [{row.ci_low:+.3f}, {row.ci_high:+.3f}]  "
                  f"ADASYN iyi/eşit/kötü {row.adasyn_better}/{row.tie}/{row.adasyn_worse}  Wilcoxon p={row.wilcoxon_p:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="sonuclar")
    parser.add_argument("--arch", default="notebook")
    args = parser.parse_args()
    frame = load_runs(args.results, args.arch)
    paper_split = frame[frame.split_seed == 0]
    paired = paired_table(paper_split)
    tables = {
        "tablo1_makale_bolmesi": mean_sd(paper_split, MAIN_METRICS + CLASS_METRICS),
        "tablo2_sinif_f1": class_table(paper_split),
        "tablo3_eslesmis_farklar": paired,
        "tablo4_bolmeler": split_table(frame),
        "tablo5_tohum0_makale_kosusu": single_run_table(frame),
        "tablo6_maliyet": cost_table(paper_split),
    }
    write_outputs(args.results, args.arch, tables)
    frame.to_csv(Path(args.results) / (("" if args.arch == "notebook" else f"{args.arch}_") + "tum_kosular.csv"),
                 index=False, float_format="%.6g")
    print_headline(frame, paired)


if __name__ == "__main__":
    main()

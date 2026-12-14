"""Pencere yapısı denetimi: örnekleyicinin çıktı sırası pencereleri nasıl etkiliyor?

Kullanım (bu klasörden):  python pencere_yapisi.py --csv ai4i2020.csv
Çıktı: sonuclar/pencere_yapisi.txt

Not defterindeki create_time_windows, bir sınıfın satırlarını dizi sırasıyla birleştirir.
ADASYN çıktısında ardışık sentetik satırlar aynı taban örnekten türer (imblearn, np.repeat ile satır sırası).
Bu yüzden ADASYN pencereleri neredeyse sabit olur. SMOTE, Borderline-SMOTE ve rastgele çoğaltmada sıra rastgeledir.
Ölçüt 1: pencere içi standart sapma (5 satırın, 10 özellik üzerinden ortalaması, MinMax ölçekli).
Ölçüt 2: ADASYN sentetik satırlarında ardışık iki satır arasındaki ortalama Öklid uzaklığı, karıştırılmış sıra ile karşılaştırılır.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import veri_hatti as vh

METHOD_ORDER = ["RUS+ADASYN", "RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+BorderlineSMOTE", "RUS+ROS", "RUS"]


def within_window_sd(windows):
    """Pencere içi standart sapma. windows: (n, 5, 10)."""
    return float(np.mean(windows.std(axis=1)))


def class_sd_row(windows, labels):
    return [within_window_sd(windows[labels == c]) if (labels == c).any() else float("nan") for c in range(6)]


def format_row(name, values):
    return f"{name:24s} " + " ".join(f"{v:6.3f}" for v in values)


def adjacent_distance(X_synthetic, order=None):
    """Ardışık satırlar arası ortalama Öklid uzaklığı."""
    rows = X_synthetic if order is None else X_synthetic[order]
    return float(np.linalg.norm(np.diff(rows, axis=0), axis=1).mean())


def build_report(csv_path, split_seed=0, run_seed=0):
    base = vh.prepare_base(csv_path)
    split = vh.prepare_split(base, split_seed)
    lines = ["Pencere yapısı denetimi (bölme %d, tohum %d)" % (split_seed, run_seed), "",
             "Ortalama pencere içi standart sapma (MinMax ölçekli özellikler)",
             f"{'':24s} " + " ".join(f"{name:>6s}" for name in vh.CLASS_NAMES)]
    reference = vh.prepare_run(base, split, "RUS+ADASYN", run_seed)
    lines.append(format_row("TEST pencereleri", class_sd_row(reference["X_test"], reference["y_test"])))
    for method in METHOD_ORDER:
        run = vh.prepare_run(base, split, method, run_seed)
        windows = np.concatenate([run["X_train"], run["X_val"]])
        labels = np.concatenate([run["y_train"], run["y_val"]])
        lines.append(format_row(method, class_sd_row(windows, labels)))
    X_res, y_res, _ = vh.resample_rows(split["X_train"], split["y_train"], base["features"], "RUS+ADASYN", run_seed)
    lines += ["", "ADASYN sentetik satırlarında ardışık iki satır arası ortalama uzaklık",
              "(özgün azınlık satırları hariç, yalnız eklenen sentetik kısım)"]
    original = vh.downsample_majority(split["X_train"], split["y_train"], base["features"], run_seed)[1]
    for cls in range(1, 6):
        start = int((original == cls).sum())
        synthetic = X_res[y_res == cls][start:]
        shuffled = np.random.default_rng(0).permutation(len(synthetic))
        lines.append(f"  {vh.CLASS_NAMES[cls]:4s} dizi sırası {adjacent_distance(synthetic):.3f} | "
                     f"karıştırılmış sıra {adjacent_distance(synthetic, shuffled):.3f} | sentetik satır {len(synthetic)}")
    lines += ["", "Yorum: ADASYN pencereleri (satırlar çıktı sırasında) azınlık sınıflarda neredeyse sabittir.",
              "Test pencereleri ve SMOTE, Borderline-SMOTE, rastgele çoğaltma pencereleri çok daha değişkendir.",
              "Satırlar karıştırıldığında ADASYN pencereleri de değişken olur (RUS+ADASYN_shuffled satırı)."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--results", default="sonuclar")
    args = parser.parse_args()
    text = build_report(args.csv)
    print(text)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    (Path(args.results) / "pencere_yapisi.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

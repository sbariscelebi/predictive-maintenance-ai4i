"""RNF tahminleri pencere yapısına mı dayanıyor? Kayıtlı tahminlerle sınanır, yeniden eğitim yoktur.

Kullanım (bu klasörden):  python rnf_pencere_analizi.py --csv ai4i2020.csv [--arch notebook|two_layer]
Çıktı: sonuclar/rnf_pencere_analizi_<arch>.txt

Arka plan: AI4I'de RNF rastgele üretilir, satırları NF satırlarından ayırt edilemez.
Test kümesinde yalnız 4 RNF satırı vardır. Not defterinin pencere kurucusu, 5'ten az satırı olan sınıfta her satırı 5 kez
yineleyerek pencere kurar. Bu yüzden test RNF pencereleri tamamen sabittir (pencere içi standart sapma 0).
NF test pencereleri ise 5 farklı satırdan oluşur.

Soru: modelin RNF tahmini "sabit pencere" ipucuna mı dayanıyor?
Ölçüt 1: NF pencereleri içinde, RNF diye işaretlenenlerin pencere içi standart sapması, işaretlenmeyenlerinkinden düşük mü?
Ölçüt 2: NF pencerelerinin pencere içi standart sapmasına göre sıralamasıyla RNF işaretlemesi arasındaki AUC (0,5 = ilişki yok).
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import calistir as cal
import veri_hatti as vh

METHODS = ["RUS+ADASYN", "RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+ROS", "RUS_eqloss"]


def window_sd(windows):
    """Pencere içi standart sapma: 5 adım boyunca, 10 özelliğin ortalaması."""
    return windows.std(axis=1).mean(axis=1)


def auc_low_sd_flags_rnf(sd, flagged):
    """Düşük SD'li pencerelerin RNF işaretlenme olasılığı (Mann-Whitney AUC). 0,5 ilişki yok, 1,0 tam ilişki."""
    pos, neg = sd[~flagged], sd[flagged]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    u = ranks[len(pos):].sum() - len(neg) * (len(neg) + 1) / 2
    return float(1 - u / (len(pos) * len(neg)))


def analyse(results, arch, method, split_seed, sd_all, y_true, seeds):
    rows = []
    for seed in seeds:
        name = cal.job_name(arch, method, split_seed, seed)
        path = Path(results) / "kosular" / f"{name}.npz"
        if not path.exists():
            continue
        pred = np.load(path)["y_pred"]
        nf = y_true == 0
        flagged = nf & (pred == 5)
        rnf = y_true == 5
        rows.append({
            "seed": seed, "nf_flagged_rnf": int(flagged.sum()),
            "sd_flagged": float(sd_all[flagged].mean()) if flagged.any() else float("nan"),
            "sd_not_flagged": float(sd_all[nf & ~flagged].mean()),
            "auc": auc_low_sd_flags_rnf(sd_all[nf], flagged[nf]),
            "rnf_hit": int((pred[rnf] == 5).sum()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--results", default="sonuclar")
    parser.add_argument("--arch", default="notebook")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()
    base = vh.prepare_base(args.csv)
    split = vh.prepare_split(base, 0)
    sd_all = window_sd(split["X_test_w"])
    y_true = split["y_test_w"]
    lines = [f"RNF ve pencere yapısı ({args.arch}, bölme 0, tohumlar {args.seeds[0]} ila {args.seeds[-1]})", "",
             "Test pencerelerinde pencere içi standart sapma (ortalama):"]
    for cls, name in enumerate(vh.CLASS_NAMES):
        lines.append(f"  {name:4s} n={int((y_true == cls).sum()):5d}  SD={sd_all[y_true == cls].mean():.3f}")
    lines += ["", "NF pencereleri içinde RNF olarak işaretlenenler (tohum ortalaması):",
              f"{'Yöntem':22s} {'işaretli':>9s} {'SD işaretli':>12s} {'SD diğer':>9s} {'AUC':>6s} {'RNF isabet (4 içinde)':>22s}"]
    summary = []
    for method in METHODS:
        table = analyse(args.results, args.arch, method, 0, sd_all, y_true, args.seeds)
        if table.empty:
            continue
        summary.append({"method": method, "n_seeds": len(table), "nf_flagged_rnf": table.nf_flagged_rnf.mean(),
                        "sd_flagged": table.sd_flagged.mean(), "sd_not_flagged": table.sd_not_flagged.mean(),
                        "auc": table.auc.mean(), "rnf_hit_of_4": table.rnf_hit.mean()})
        lines.append(f"{method:22s} {table.nf_flagged_rnf.mean():9.1f} {table.sd_flagged.mean():12.3f} "
                     f"{table.sd_not_flagged.mean():9.3f} {table.auc.mean():6.2f} {table.rnf_hit.mean():22.2f}")
    lines += ["", "AUC 0,5: düşük SD'li pencerelerin RNF işaretlenmesiyle ilişki yok. AUC 1,0: işaretlenenler hep en düşük SD'li pencereler.",
              "RNF test pencereleri tamamen sabittir (SD 0). Bu, NF pencerelerinin hiçbirinde görülmeyen bir özelliktir."]
    text = "\n".join(lines)
    print(text)
    out = Path(args.results) / f"rnf_pencere_analizi_{args.arch}.txt"
    out.write_text(text + "\n", encoding="utf-8")
    pd.DataFrame(summary).to_csv(Path(args.results) / f"rnf_pencere_analizi_{args.arch}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()

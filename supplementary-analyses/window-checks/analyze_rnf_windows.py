"""Compare RNF predictions with within-window variability using saved probabilities.

    python analyze_rnf_windows.py --csv ai4i2020.csv --arch notebook"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import run_experiments as cal
import data_pipeline as vh

METHODS = ["RUS+ADASYN", "RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+ROS", "RUS_eqloss"]


def window_sd(windows):
    """Average the within-window standard deviation over the ten features."""
    return windows.std(axis=1).mean(axis=1)


def auc_low_sd_flags_rnf(sd, flagged):
    """Measure the association between lower within-window SD and RNF predictions with Mann-Whitney AUC."""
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
        path = Path(results) / "runs" / f"{name}.npz"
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
    parser.add_argument("--results", default="results")
    parser.add_argument("--arch", default="notebook")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()
    base = vh.prepare_base(args.csv)
    split = vh.prepare_split(base, 0)
    sd_all = window_sd(split["X_test_w"])
    y_true = split["y_test_w"]
    lines = [f"RNF and window structure ({args.arch}, split 0, seeds {args.seeds[0]} ila {args.seeds[-1]})", "",
             "Mean within-window standard deviation of test windows:"]
    for cls, name in enumerate(vh.CLASS_NAMES):
        lines.append(f"  {name:4s} n={int((y_true == cls).sum()):5d}  SD={sd_all[y_true == cls].mean():.3f}")
    lines += ["", "NF windows predicted as RNF, averaged across seeds:",
              f"{"Method":22s} {"flagged":>9s} {"flagged SD":>12s} {"other SD":>9s} {'AUC':>6s} {"RNF hits (of 4)":>22s}"]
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
    lines += ["", "An AUC of 0.5 indicates no association; 1.0 indicates that flagged windows all have the lowest SD."]
    text = "\n".join(lines)
    print(text)
    out = Path(args.results) / f"rnf_window_analysis_{args.arch}.txt"
    out.write_text(text + "\n", encoding="utf-8")
    pd.DataFrame(summary).to_csv(Path(args.results) / f"rnf_window_analysis_{args.arch}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()

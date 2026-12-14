"""Generate summary tables, a workbook, and figures from experiment records.

    python generate_reports.py --out results"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_pipeline import CLASS_NAMES, DISPLAY_NAMES, METHODS

PAPER = "RUS+ADASYN"
OVERSAMPLERS = ["RUS+ADASYN", "RUS+SMOTE", "RUS+BorderlineSMOTE", "RUS+ROS", "RUS+SMOTETomek", "RUS+SMOTEENN"]
STYLE = {"font.family": "DejaVu Sans", "font.weight": "normal", "axes.labelweight": "normal", "text.color": "black",
         "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "figure.facecolor": "white",
         "axes.facecolor": "white", "svg.fonttype": "path"}


def load_runs(out):
    rows = []
    for path in sorted(glob.glob(os.path.join(out, "runs", "*.jsonl"))):
        with open(path) as fh:
            rows += [json.loads(line) for line in fh]
    return pd.DataFrame(rows)


def load_best(out):
    best = {}
    for path in glob.glob(os.path.join(out, "best_parameters", "*.json")):
        with open(path) as fh:
            record = json.load(fh)
        best[record["method"]] = record
    return best


def ordered_methods(df):
    return [m for m in METHODS if m in set(df["method"])]


def mean_sd(series, digits=3):
    return f"{series.mean():.{digits}f} ({series.std(ddof=1):.{digits}f})"


def main_split_runs(runs):
    return runs[(runs["stage"] == "seed") & (runs["split_seed"] == 0)]


def table_main(runs, best):
    """Summarize the mean and standard deviation across ten seeds on the primary split."""
    seeds = main_split_runs(runs)
    rows = []
    for method in ordered_methods(seeds):
        d = seeds[seeds["method"] == method]
        bp = best[method]["best_params"]
        row = {"method": method, "display_name": DISPLAY_NAMES[method], "n_seeds": len(d),
               "units": bp["units"], "dropout_rate": bp["dropout_rate"], "learning_rate": bp["learning_rate"],
               "batch_size": bp["batch_size"], "grid_val_macro_f1": best[method]["val_macro_f1"]}
        for metric in ["macro_f1", "macro_f1_no_rnf", "mcc", "balanced_accuracy", "accuracy", "weighted_f1",
                       "nf_false_alarms", "faults_missed_as_nf", "predicted_RNF"]:
            row[f"{metric}_mean"] = d[metric].mean()
            row[f"{metric}_sd"] = d[metric].std(ddof=1)
        for name in CLASS_NAMES:
            row[f"f1_{name}_mean"] = d[f"f1_{name}"].mean()
        row["synthetic_rows"] = d["synthetic_rows"].mean()
        row["train_windows"] = d["train_windows"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(values, n_boot=10000, seed=2026):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def table_paired(runs):
    """Calculate paired differences between ADASYN and each alternative using matching seeds."""
    seeds = main_split_runs(runs)
    paper = seeds[seeds["method"] == PAPER].set_index("run_seed")
    rows = []
    for method in ordered_methods(seeds):
        if method == PAPER:
            continue
        other = seeds[seeds["method"] == method].set_index("run_seed")
        common = paper.index.intersection(other.index)
        row = {"method": method, "display_name": DISPLAY_NAMES[method], "n_pairs": len(common)}
        for metric in ["macro_f1", "mcc", "nf_false_alarms"]:
            diff = paper.loc[common, metric] - other.loc[common, metric]
            low, high = bootstrap_ci(diff.values)
            row[f"{metric}_diff_mean"] = diff.mean()
            row[f"{metric}_diff_ci_low"] = low
            row[f"{metric}_diff_ci_high"] = high
            row[f"{metric}_adasyn_higher"] = int((diff > 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def table_splits(runs, metric):
    """Summarize seed 0 across five splits, including seed 0 from the primary split."""
    base = runs[((runs["stage"] == "seed") & (runs["split_seed"] == 0) & (runs["run_seed"] == 0)) |
                (runs["stage"] == "split")]
    pivot = base.pivot_table(index="method", columns="split_seed", values=metric, aggfunc="first")
    pivot = pivot.reindex([m for m in METHODS if m in pivot.index])
    pivot.columns = [f"split{c}" for c in pivot.columns]
    pivot["mean"] = pivot.mean(axis=1)
    pivot["sd"] = pivot.drop(columns=["mean"]).std(axis=1, ddof=1)
    return pivot.reset_index()


def split_ranks(split_table):
    """Rank methods by macro-F1 on each split and count ADASYN's first-place ranks."""
    cols = [c for c in split_table.columns if c.startswith("split")]
    t = split_table.set_index("method")[cols]
    summary = {"splits": len(cols),
               "adasyn_best_all_methods": int(sum(t[c].idxmax() == PAPER for c in cols)),
               "adasyn_best_oversamplers": int(sum(t.loc[[m for m in OVERSAMPLERS if m in t.index], c].idxmax() == PAPER
                                                   for c in cols)),
               "best_method_per_split": {c: t[c].idxmax() for c in cols}}
    ranks = t.rank(ascending=False, method="min").astype(int)
    ranks.columns = [f"rank_{c}" for c in cols]
    return ranks.reset_index(), summary


def table_seed0_classes(runs):
    """Report class precision, recall, and F1 for seed 0 on the primary split."""
    d = runs[(runs["stage"] == "seed") & (runs["split_seed"] == 0) & (runs["run_seed"] == 0)]
    rows = []
    for method in ordered_methods(d):
        r = d[d["method"] == method].iloc[0]
        for name in CLASS_NAMES:
            rows.append({"method": method, "class": name, "precision": r[f"precision_{name}"],
                         "recall": r[f"recall_{name}"], "f1": r[f"f1_{name}"], "support": r[f"support_{name}"],
                         "predicted": r[f"predicted_{name}"]})
        rows.append({"method": method, "class": "macro avg", "f1": r["macro_f1"], "support": r["test_windows"]})
        rows.append({"method": method, "class": "accuracy", "f1": r["accuracy"], "support": r["test_windows"]})
    return pd.DataFrame(rows)


def table_times(runs, best, out):
    """Combine training times and inference benchmarks."""
    seeds = main_split_runs(runs)
    rows = []
    for method in ordered_methods(seeds):
        d = seeds[seeds["method"] == method]
        rows.append({"method": method, "display_name": DISPLAY_NAMES[method],
                     "grid_total_train_s": best[method]["grid_total_train_seconds"],
                     "best_config_train_s_mean": d["train_seconds"].mean(),
                     "best_config_train_s_sd": d["train_seconds"].std(ddof=1),
                     "epochs_mean": d["epochs_run"].mean(), "train_windows": d["train_windows"].mean()})
    table = pd.DataFrame(rows)
    path = os.path.join(out, "inference_timing_1_threads.csv")
    if os.path.exists(path):
        table = table.merge(pd.read_csv(path), on="method", how="left")
    return table


def table_grid(out):
    frames = []
    for path in sorted(glob.glob(os.path.join(out, "grid", "*.csv"))):
        frame = pd.read_csv(path)
        frame.insert(0, "method", os.path.basename(path)[:-4])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def paper_table_md(main, times):
    """Write a Markdown summary of the resampling comparison."""
    t = main.merge(times[["method"] + [c for c in ["per_window_ms", "single_window_ms"] if c in times]],
                   on="method", how="left")
    lines = ["| Method | Selected units / dropout / lr / batch | Macro-F1, mean (SD) | MCC, mean (SD) | "
             "NF false alarms (of 1926) | TWF F1 | RNF F1 | Inference per window (ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        per_window = f"{r['per_window_ms']:.3f}" if "per_window_ms" in r and pd.notna(r["per_window_ms"]) else "-"
        lines.append(f"| {r['display_name']} | {r['units']} / {r['dropout_rate']} / {r['learning_rate']:g} / "
                     f"{r['batch_size']} | {r['macro_f1_mean']:.3f} ({r['macro_f1_sd']:.3f}) | "
                     f"{r['mcc_mean']:.3f} ({r['mcc_sd']:.3f}) | {r['nf_false_alarms_mean']:.1f} | "
                     f"{r['f1_TWF_mean']:.2f} | {r['f1_RNF_mean']:.2f} | {per_window} |")
    return "\n".join(lines) + "\n"


def figure_metrics(runs, out):
    """Plot the mean and standard deviation across ten seeds and show each seed as a point."""
    seeds = main_split_runs(runs)
    methods = ordered_methods(seeds)[::-1]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
        for ax, metric, label, panel in [(axes[0], "macro_f1", "Macro-F1", "(a)"), (axes[1], "mcc", "MCC", "(b)")]:
            for y, method in enumerate(methods):
                values = seeds[seeds["method"] == method][metric].values
                color = method_color(method)
                ax.scatter(values, np.full(len(values), y), s=22, color=color, alpha=0.35, zorder=2)
                ax.errorbar(values.mean(), y, xerr=values.std(ddof=1), fmt="o", color=color, markersize=10,
                            capsize=6, linewidth=2.2, zorder=3)
            ax.set_xlabel(label, fontsize=24, labelpad=10)
            ax.tick_params(axis="both", labelsize=18)
            ax.grid(True, axis="x", color="#D9D9D9", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.text(0.01, 1.01, panel, transform=ax.transAxes, fontsize=22, va="bottom")
        axes[0].set_yticks(range(len(methods)))
        axes[0].set_yticklabels([DISPLAY_NAMES[m] for m in methods], fontsize=17)
        fig.tight_layout()
        save_figure(fig, out, "figure_1_macro_f1_mcc")


def figure_class_f1(main, out):
    """Plot mean class-level F1 across ten seeds on the primary split."""
    data = main.set_index("display_name")[[f"f1_{c}_mean" for c in CLASS_NAMES]]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(12, 9))
        image = ax.imshow(data.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data.values[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=15,
                        color="white" if value > 0.6 else "black")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, fontsize=18)
        ax.set_yticks(range(data.shape[0]))
        ax.set_yticklabels(data.index, fontsize=15)
        ax.set_xlabel("Class", fontsize=22, labelpad=10)
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.ax.tick_params(labelsize=15)
        colorbar.set_label("Mean F1-score (10 seeds)", fontsize=18)
        fig.tight_layout()
        save_figure(fig, out, "figure_2_class_f1")


def method_color(method):
    """Use orange for the primary ADASYN method, yellow for fixed settings, and blue otherwise."""
    return {"RUS+ADASYN": "#D55E00", "RUS+ADASYN_table2": "#E69F00"}.get(method, "#0072B2")


FIGURE3_EXCLUDED = ["RUS_paperloss", "None_paperloss"]


def figure_tradeoff(main, out):
    """Plot mean macro-F1 against mean NF false alarms and identify methods by numbered markers."""
    from adjustText import adjust_text

    shown = main[~main["method"].isin(FIGURE3_EXCLUDED)]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(13, 8))
        legend_lines, labels = [], []
        for number, (_, r) in enumerate(shown.iterrows(), start=1):
            color = method_color(r["method"])
            ax.errorbar(r["nf_false_alarms_mean"], r["macro_f1_mean"], xerr=r["nf_false_alarms_sd"],
                        yerr=r["macro_f1_sd"], fmt="o", color=color, markersize=9, capsize=4, linewidth=1.3,
                        alpha=0.9)
            labels.append(ax.text(r["nf_false_alarms_mean"], r["macro_f1_mean"], str(number), fontsize=16,
                                  color="black"))
            legend_lines.append(f"{number}  {r['display_name']}")
        adjust_text(labels, ax=ax, expand=(1.6, 1.8), arrowprops=dict(arrowstyle="-", color="grey", lw=0.8))
        ax.set_xlabel("NF false alarms on the test set (of 1,926 NF windows)", fontsize=20, labelpad=10)
        ax.set_ylabel("Macro-F1", fontsize=20, labelpad=10)
        ax.tick_params(axis="both", labelsize=16)
        ax.grid(True, color="#D9D9D9", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.text(1.02, 1.0, "\n".join(legend_lines), transform=ax.transAxes, fontsize=13, va="top", ha="left",
                linespacing=1.6)
        fig.tight_layout()
        save_figure(fig, out, "figure_3_macro_f1_false_alarms")


def save_figure(fig, out, name):
    folder = os.path.join(out, "figures")
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(folder, f"{name}.svg"), format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    runs, best = load_runs(args.out), load_best(args.out)
    tables_dir = os.path.join(args.out, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    main_table = table_main(runs, best)
    paired = table_paired(runs)
    splits_f1, splits_mcc = table_splits(runs, "macro_f1"), table_splits(runs, "mcc")
    ranks, rank_summary = split_ranks(splits_f1)
    seed0 = table_seed0_classes(runs)
    times = table_times(runs, best, args.out)
    grid = table_grid(args.out)
    tables = {"A_primary_split_ten_seeds": main_table, "B_paired_differences": paired, "C_split_macro_f1": splits_f1,
              "C_split_mcc": splits_mcc, "C_split_ranks": ranks, "D_seed_0_class_metrics": seed0,
              "E_timing": times, "F_all_grid_runs": grid, "G_all_runs": runs.drop(columns=["confusion_matrix"])}
    for name, table in tables.items():
        table.to_csv(os.path.join(tables_dir, f"{name}.csv"), index=False)
    with pd.ExcelWriter(os.path.join(args.out, "results_summary.xlsx")) as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)
    with open(os.path.join(tables_dir, "split_summary.json"), "w") as fh:
        json.dump(rank_summary, fh, indent=1)
    with open(os.path.join(args.out, "resampling_summary.md"), "w") as fh:
        fh.write(paper_table_md(main_table, times))
    figure_metrics(runs, args.out)
    figure_class_f1(main_table, args.out)
    figure_tradeoff(main_table, args.out)
    print(main_table[["method", "units", "dropout_rate", "learning_rate", "batch_size", "macro_f1_mean",
                      "macro_f1_sd", "mcc_mean", "nf_false_alarms_mean"]].round(3).to_string(index=False))
    print(rank_summary)


if __name__ == "__main__":
    main()

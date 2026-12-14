"""Sonuç şekilleri. Kullanım (bu klasörden):  python sekil.py [--sonuc sonuclar] [--arch notebook]

Girdi : sonuclar/tum_kosular.csv ve sonuclar/tablo3_eslesmis_farklar.csv (raporla.py üretir).
Çıktı : PNG (300 dpi) ve vektör PDF, ayrıca her şeklin değerlerini içeren CSV (şeklin tablo karşılığı).
  sekil1_makale_bolmesi   Makale bölmesi, her tohum bir nokta: macro-F1, RNF'siz macro-F1, NF yanlış alarmı
  sekil2_adasyn_farklari  RUS+ADASYN eksi diğer koşul, eşleşmiş fark ve %95 bootstrap aralığı
  sekil3_sinif_f1         Sınıf bazında F1, her tohum bir nokta
Şekil metinleri İngilizcedir (makale eki olarak kullanılabilsin diye).
Renk koşulu izler (sabit yuva). Renk tek başına taşıyıcı değildir: satır etiketi ve işaret biçimi de vardır.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PAPER = "RUS+ADASYN"
ROWS = ["RUS+ADASYN", "RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+BorderlineSMOTE", "RUS+ROS", "RUS_eqloss", "Original_eqloss"]
# Makale kaybıyla çalışan RUS ve Original koşulları şekillerde yoktur (aşırı sınıf ağırlığı nedeniyle çok kötüdür). Tablolardadır.
LABELS = {
    "RUS+ADASYN": "RUS + ADASYN (paper)", "RUS+ADASYN_shuffled": "RUS + ADASYN, rows shuffled (control)", "RUS+SMOTE": "RUS + SMOTE", "RUS+BorderlineSMOTE": "RUS + Borderline-SMOTE",
    "RUS+ROS": "RUS + random oversampling", "RUS": "RUS only, paper loss", "RUS_eqloss": "RUS only, equal weights",
    "Original": "No resampling, paper loss", "Original_eqloss": "No resampling, equal weights",
}
# Sabit yuva: koşul -> renk. Palet doğrulandı (validate_palette: tüm kapılar geçti, düşük karşıtlık için doğrudan etiket var).
COLORS = {
    "RUS+ADASYN": "#257de0", "RUS+SMOTE": "#f47230", "RUS+BorderlineSMOTE": "#00b894", "RUS+ROS": "#f2a600",
    "RUS_eqloss": "#ee7fac", "Original_eqloss": "#008a17", "RUS+ADASYN_shuffled": "#6a4ce2",
}
MARKERS = {m: ("D" if m.endswith("eqloss") else "s" if m.endswith("shuffled") else "o") for m in ROWS}
INK, INK_SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COMPARATORS = ["RUS+ADASYN_shuffled", "RUS+SMOTE", "RUS+BorderlineSMOTE", "RUS+ROS", "RUS_eqloss", "Original_eqloss"]


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_SECONDARY,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "xtick.color": INK_SECONDARY, "ytick.color": INK, "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })


def style_axis(ax, rows, show_labels):
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABELS[m] for m in rows])
    ax.tick_params(axis="y", labelleft=show_labels, length=0)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=3, color=AXIS)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for tick in ax.get_yticklabels():
        if tick.get_text() == LABELS[PAPER]:
            tick.set_fontweight("bold")


def strip_panel(ax, frame, metric, rows, show_labels):
    """Her tohum küçük bir nokta, ortalama büyük işaret. Satır başına tek koşul."""
    lows, highs = [], []
    for position, method in enumerate(rows):
        values = frame[frame.method == method].sort_values("run_seed")[metric].to_numpy(dtype=float)
        jitter = np.linspace(-0.16, 0.16, len(values))
        ax.plot(values, position + jitter, linestyle="none", marker=MARKERS[method], markersize=3.6,
                markerfacecolor=COLORS[method], markeredgecolor="none", alpha=0.55, zorder=2)
        ax.plot([values.mean()], [position], linestyle="none", marker=MARKERS[method], markersize=8.5,
                markerfacecolor=COLORS[method], markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=3)
        lows.append(values.min())
        highs.append(values.max())
    span = max(max(highs) - min(lows), 1e-9)
    ax.set_xlim(min(lows) - 0.06 * span, max(highs) + 0.06 * span)
    style_axis(ax, rows, show_labels)


def legend_handles():
    gray = "#8a8a8a"
    return [
        Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor=gray, markeredgecolor=SURFACE,
               label="Paper loss (class-frequency weights)"),
        Line2D([], [], linestyle="none", marker="D", markersize=6, markerfacecolor=gray, markeredgecolor=SURFACE,
               label="Equal class weights"),
        Line2D([], [], linestyle="none", marker="s", markersize=6, markerfacecolor=gray, markeredgecolor=SURFACE,
               label="Control (row order shuffled)"),
        Line2D([], [], linestyle="none", marker="o", markersize=3.6, markerfacecolor=gray, markeredgecolor="none",
               alpha=0.7, label="One training seed (small)"),
        Line2D([], [], linestyle="none", marker="o", markersize=8.5, markerfacecolor=gray, markeredgecolor=SURFACE,
               label="Mean over seeds (large)"),
    ]


def figure_main(frame):
    panels = (("macro_f1", "(a) Macro-F1, six classes"),
              ("macro_f1_no_rnf", "(b) Macro-F1 without RNF (five classes)"),
              ("nf_false_alarms", "(c) NF windows flagged as faults (of 1,926)"))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    for index, (ax, (metric, title)) in enumerate(zip(axes, panels)):
        strip_panel(ax, frame, metric, ROWS, show_labels=index == 0)
        ax.set_title(title)
        ax.set_xlabel("Test set, 10 training seeds" if metric != "nf_false_alarms" else "Count, lower is better")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def figure_differences(paired):
    panels = (("macro_f1", "(a) Macro-F1"), ("macro_f1_no_rnf", "(b) Macro-F1 without RNF"),
              ("mcc", "(c) MCC"), ("nf_false_alarms", "(d) NF false alarms (count)"))
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.5))
    for index, (ax, (metric, title)) in enumerate(zip(axes, panels)):
        part = paired[paired.metric == metric].copy()
        part["method"] = part.comparison.str.replace(f"{PAPER} minus ", "", regex=False)
        part = part.set_index("method").reindex(COMPARATORS)
        for position, method in enumerate(COMPARATORS):
            row = part.loc[method]
            ax.hlines(position, row.ci_low, row.ci_high, color=COLORS[method], linewidth=1.8, zorder=2)
            ax.plot([row.mean_diff], [position], linestyle="none", marker=MARKERS[method], markersize=8,
                    markerfacecolor=COLORS[method], markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=3)
        ax.axvline(0, color=INK_SECONDARY, linewidth=1.0, zorder=1)
        low, high = min(0.0, part.ci_low.min()), max(0.0, part.ci_high.max())
        span = max(high - low, 1e-9)
        ax.set_xlim(low - 0.08 * span, high + 0.08 * span)
        style_axis(ax, COMPARATORS, show_labels=index == 0)
        ax.set_title(title)
        better = "positive = ADASYN better" if metric != "nf_false_alarms" else "positive = ADASYN worse"
        ax.set_xlabel(f"ADASYN minus comparator\n({better})")
    fig.text(0.5, -0.09, "Mean paired difference over 10 seeds (same split, same seed) with 95% bootstrap interval. "
             "Paper-loss baselines (RUS only, no resampling) are in the CSV table.", ha="center", fontsize=8.5,
             color=INK_SECONDARY)
    fig.tight_layout()
    return fig


def figure_classes(frame):
    classes = ("TWF", "HDF", "PWF", "OSF", "RNF")
    support = {c: int(frame[f"support_{c}"].iloc[0]) for c in classes}
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 4.3))
    for index, (ax, cls) in enumerate(zip(axes, classes)):
        strip_panel(ax, frame, f"f1_{cls}", ROWS, show_labels=index == 0)
        ax.set_title(f"{cls} (n = {support[cls]} test windows)")
        ax.set_xlabel("F1, 10 training seeds")
        ax.set_xlim(-0.03, 1.03)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def twin_tables(frame, paired, folder):
    """Şekillerin değerleri: renge güvenmeden okunabilsin diye CSV olarak da verilir."""
    metrics = ["macro_f1", "macro_f1_no_rnf", "nf_false_alarms"] + [f"f1_{c}" for c in ("TWF", "HDF", "PWF", "OSF", "RNF")]
    rows = []
    for method in ROWS:
        part = frame[frame.method == method]
        for metric in metrics:
            values = part[metric].to_numpy(dtype=float)
            rows.append({"method": method, "metric": metric, "n_seeds": len(values), "mean": values.mean(),
                         "sd": values.std(ddof=1), "min": values.min(), "max": values.max()})
    pd.DataFrame(rows).to_csv(folder / "sekil1_ve_sekil3_veri.csv", index=False, float_format="%.6g")
    shown = paired[paired.comparison.str.replace(f"{PAPER} minus ", "", regex=False).isin(COMPARATORS)]
    shown.to_csv(folder / "sekil2_veri.csv", index=False, float_format="%.6g")


def save(fig, folder, name):
    for extension, options in (("png", dict(dpi=300)), ("pdf", dict())):
        fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight", **options)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sonuc", default="sonuclar")
    args = parser.parse_args()
    folder = Path(args.sonuc)
    frame = pd.read_csv(folder / "tum_kosular.csv")
    frame = frame[frame.split_seed == 0]
    paired = pd.read_csv(folder / "tablo3_eslesmis_farklar.csv")
    set_style()
    save(figure_main(frame), folder, "sekil1_makale_bolmesi")
    save(figure_differences(paired), folder, "sekil2_adasyn_farklari")
    save(figure_classes(frame), folder, "sekil3_sinif_f1")
    twin_tables(frame, paired, folder)
    print("Şekiller yazıldı:", folder)


if __name__ == "__main__":
    main()

"""Regenerate the data charts used in the paper (figures/*.pdf).

Every number below is taken from docs/RESULTS-2026-09.md and docs/detection.md.
Run: python make_charts.py   (needs matplotlib, numpy)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Latin Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.edgecolor": "#bdbcb8",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ebeae6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def score_curve():
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    raw = np.linspace(0, 200, 400)
    score = 100 * (1 - np.exp(-raw / 50))
    bands = [(0, 10, "benign"), (10, 25, "low"), (25, 50, "medium"), (50, 75, "high"), (75, 100, "critical")]
    shades = ["#f4f3f0", "#eef4fb", "#dce9f8", "#c6dbf4", "#aac9ef"]
    for (lo, hi, name), shade in zip(bands, shades):
        ax.axhspan(lo, hi, color=shade, lw=0, zorder=0)
        ax.text(203, (lo + hi) / 2, name, va="center", fontsize=8, color=INK2)
    ax.plot(raw, score, color=BLUE, lw=2)
    for x, label, dy in [(45, "one strong rule at full\nconfidence ($R=45$)", -30), (85, "two independent strong\nrules ($R=85$)", -34)]:
        y = 100 * (1 - np.exp(-x / 50))
        ax.plot([x], [y], "o", ms=6, color=ORANGE, mec="white", mew=1.5, zorder=5)
        ax.annotate(label, (x, y), xytext=(x + 12, y + dy), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 100)
    ax.set_xlabel(r"raw evidence  $R=\sum_i w_i c_i$")
    ax.set_ylabel("risk score $S$")
    ax.grid(False)
    save(fig, "score-curve.pdf")


def corpus_funnel():
    stages = ["Assembled", "Size/coverage\nfilter", "Exact\ndeduplication", "Clustered\n(cosine 0.999)",
              "Training\nsplit", "Training +\nnpm negatives"]
    benign = [8361, 7529, 7529, 2047, 1694, 1721]
    malicious = [76, 76, 76, 20, 14, 14]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    x = np.arange(len(stages))
    w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, benign, w, color=BLUE, label="benign")
    b2 = ax.bar(x + w / 2 + 0.01, malicious, w, color=ORANGE, label="malicious")
    ax.set_yscale("log")
    ax.set_ylim(5, 30000)
    ax.set_xticks(x, stages, fontsize=8)
    ax.set_ylabel("modules (log scale)")
    for bars, vals in [(b1, benign), (b2, malicious)]:
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v * 1.12, f"{v:,}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(25, color=INK2, lw=0.8, ls="--", label="minimum training positives (25)")
    ax.legend(loc="upper right", ncol=3, fontsize=7.5)
    ax.grid(axis="x", visible=False)
    save(fig, "corpus-funnel.pdf")


def classifier_vs_rules():
    metrics = ["Precision", "Recall", "F1", "ROC AUC"]
    configs = {
        "Classifier": [0.302, 0.929, 0.456, 0.995],
        "Heuristics": [0.167, 0.214, 0.188, 0.716],
        "Classifier + hard negatives": [0.250, 0.786, 0.379, 0.989],
        "Heuristics + hard negatives": [0.150, 0.214, 0.176, 0.714],
    }
    colours = [BLUE, ORANGE, "#8fb8ea", "#f4ab8c"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    x = np.arange(len(metrics))
    w = 0.2
    for i, (name, vals) in enumerate(configs.items()):
        bars = ax.bar(x + (i - 1.5) * (w + 0.01), vals, w, color=colours[i], label=name)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("5-fold score")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=7.5)
    save(fig, "classifier-vs-rules.pdf")


def family_coverage():
    families = ["CryptoNight (4 variants)", "Argon2d (Nimiq)", "RandomX", "Equihash", "webminer / minero / yespower"]
    total = [38, 2, 2, 31, 3]
    flagged = [38, 2, 1, 0, 0]
    fig, ax = plt.subplots(figsize=(6.2, 2.1))
    y = np.arange(len(families))[::-1]
    ax.barh(y, total, 0.55, color="#e4e3df", label="verified samples")
    ax.barh(y, flagged, 0.55, color=BLUE, label="flagged medium or above")
    for yy, f, t in zip(y, flagged, total):
        ax.text(t + 0.6, yy, f"{f} / {t}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, families)
    ax.set_xlim(0, 44)
    ax.set_xlabel("samples")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "family-coverage.pdf")


def escape_density():
    sources = ["react-dom.production.js", "typescript.js", "esquery.esm.min.js", "ajv.min.js",
               "hex-escaped payload", "packed payload"]
    # react-dom measures 0.000%; drawn at a small floor so it is visible on a log axis.
    values = [0.0005, 0.006, 0.131, 0.928, 54.8, 98.9]
    labels = ["0.000%", "0.006%", "0.131%", "0.928%", "54.8%", "98.9%"]
    colours = [BLUE] * 4 + [ORANGE] * 2
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    y = np.arange(len(sources))[::-1]
    ax.barh(y, values, 0.55, color=colours)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 900)
    for yy, v, l in zip(y, values, labels):
        ax.text(v * 1.3, yy, l, va="center", fontsize=8, color=INK)
    ax.axvline(5, color=INK, lw=1, ls="--")
    ax.text(5.6, 5.3, "threshold 5%", fontsize=8, color=INK)
    ax.set_yticks(y, sources)
    ax.set_xlabel("escape density, % of characters (log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=BLUE, label="production bundle"), Patch(color=ORANGE, label="obfuscated payload")],
              loc="upper right", fontsize=7.5)
    save(fig, "escape-density.pdf")


if __name__ == "__main__":
    score_curve()
    corpus_funnel()
    classifier_vs_rules()
    family_coverage()
    escape_density()
    print("charts written to", OUT)

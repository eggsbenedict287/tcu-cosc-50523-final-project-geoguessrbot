"""Extra charts from a finished run's results JSON (numpy + matplotlib only).

Reads ``results/<backbone>/<run_name>.json`` and writes into ``--out``/figures:

    test_top1_by_country.png   top-1 accuracy of every country (= recall), sorted, with the overall top-1
    test_topk_curve.png        test top-k accuracy for k = 1..10, with top-1 and top-5 labelled
    macro_f1_by_country.png    F1 of every country, sorted, with the macro-F1 (their mean) as a line
    precision_vs_recall.png    one dot per country: precision (x) vs recall (y), hardest countries named
    val_metrics_by_epoch.png   val top-1, val top-5 and val macro-F1 after every epoch

What is NOT possible from the JSON: per-country top-5. The file stores the confusion matrix
(top-1 predictions only), not each image's probabilities. Test is also evaluated once at the
end, so there is no per-epoch test curve; the per-epoch chart is validation.

Usage (repo root):
    python scripts/plot_test_metrics.py --results docs/TT-efficient-net-b0/results/effb0v2_FINAL.json \
        --out docs/TT-efficient-net-b0
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _country_bars(values: dict, ylabel: str, title: str, ref: float, ref_label: str, path: Path) -> None:
    items = sorted(values.items(), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.bar(range(len(items)), [100 * v for _, v in items], color=BLUE, width=0.72)
    ax.axhline(100 * ref, color=ORANGE, lw=2)
    ax.text(0, 100 * ref + 1.5, ref_label, color=INK, ha="left", va="bottom", fontsize=10)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([c for c, _ in items], rotation=90, fontsize=6)
    ax.set(ylabel=ylabel, title=title, xlim=(-1, len(items)), ylim=(0, 105))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for i in (0, 1, 2, len(items) - 1):  # label only the extremes
        c, v = items[i]
        ax.text(i, 100 * v + 1.2, f"{100 * v:.0f}", ha="center", fontsize=7, color=INK)
    _save(fig, path)


def plot_top1_by_country(test: dict, path: Path) -> None:
    recall = {c: v["recall"] for c, v in test["per_class"].items()}
    _country_bars(recall, "top-1 accuracy (%)", "Test top-1 accuracy per country (111 countries, sorted)",
                  test["top1_acc"], f"overall test top-1 {100 * test['top1_acc']:.1f}%", path)


def plot_topk(test: dict, chance: float, path: Path) -> None:
    ks = np.arange(1, 11)
    vals = 100 * np.array(test["topk_curve"])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(ks, vals, color=BLUE, lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
    ax.axhline(100 * chance, color=INK2, ls=":", lw=1.5)
    ax.text(10, 100 * chance + 1.5, "chance (top-1) 0.9%", ha="right", color=INK2, fontsize=9)
    for k in (1, 3, 5, 10):  # selective labels
        ax.annotate(f"top-{k}: {vals[k - 1]:.1f}%", (k, vals[k - 1]), textcoords="offset points",
                    xytext=(8, -16 if k == 1 else -14), color=INK, fontsize=10, fontweight="bold" if k in (1, 5) else None)
    ax.set(xlabel="k (the true country is among the model's k best guesses)", ylabel="accuracy (%)",
           title="Test top-k accuracy", xticks=ks, ylim=(0, 102))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_f1_by_country(test: dict, path: Path) -> None:
    f1 = {c: v["f1-score"] for c, v in test["per_class"].items()}
    _country_bars(f1, "F1 (x100)", "Test F1 per country (sorted); the line is macro-F1, the mean of these 111 bars",
                  test["macro_f1"], f"macro-F1 {test['macro_f1']:.3f}", path)


def plot_precision_recall(test: dict, path: Path) -> None:
    pc = test["per_class"]
    codes = list(pc)
    p = np.array([pc[c]["precision"] for c in codes]) * 100
    r = np.array([pc[c]["recall"] for c in codes]) * 100
    f1 = np.array([pc[c]["f1-score"] for c in codes])
    fig, ax = plt.subplots(figsize=(7, 6.2))
    ax.plot([0, 100], [0, 100], color=INK2, ls=":", lw=1.2)
    ax.text(98, 24, "dotted line: precision = recall\nbelow it: over-predicted country (low precision)",
            ha="right", va="bottom", color=INK2, fontsize=9)
    ax.scatter(p, r, s=36, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    off = {"CZ": (-20, -13), "IT": (6, -13), "ES": (6, -13)}  # keep neighbouring labels apart
    for i in np.argsort(f1)[:8]:  # name only the 8 hardest by F1
        ax.annotate(codes[i], (p[i], r[i]), textcoords="offset points", xytext=off.get(codes[i], (6, 5)),
                    fontsize=9, color=INK)
    ax.set(xlabel="precision (%): of images predicted as this country, how many were right",
           ylabel="recall (%): of this country's images, how many were found",
           title="Precision vs recall per country (test)", xlim=(20, 102), ylim=(20, 102))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_val_by_epoch(res: dict, path: Path) -> None:
    h = res["history"]
    ep = [r["epoch"] for r in h]
    series = [("val top-1", [100 * r["val_top1"] for r in h], BLUE),
              ("val top-5", [100 * r["val_top5"] for r in h], ORANGE),
              ("val macro-F1 (x100)", [100 * r["val_macro_f1"] for r in h], AQUA)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    dy = {"val top-1": -2.0, "val macro-F1 (x100)": 2.0, "val top-5": 0.0}  # top-1 and F1 nearly coincide
    for name, ys, col in series:
        dash = (0, (4, 3)) if "F1" in name else "-"
        ax.plot(ep, ys, color=col, lw=2, ls=dash, marker="o", ms=6, mec=SURFACE, mew=1.5, label=name)
        ax.text(ep[-1] + 0.25, ys[-1] + dy[name], f"{ys[-1]:.1f}", color=INK, va="center", fontsize=9)
    be = res["best_epoch"]
    ax.axvline(be, color=INK2, ls="--", lw=1)
    ax.text(be + 0.15, 42, f"saved epoch ({be}),\nchosen by lowest val loss", color=INK2, fontsize=9)
    ax.set(xlabel="epoch", ylabel="score (%)", title="Validation metrics after each epoch (test is only scored once, at the end)",
           xticks=ep, ylim=(20, 100), xlim=(0.5, ep[-1] + 1.2))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left")
    _save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="path to <run_name>.json")
    ap.add_argument("--out", required=True, help="output directory (figures/ is created inside)")
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text())
    test = res["test"]
    fig_dir = Path(args.out) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_top1_by_country(test, fig_dir / "test_top1_by_country.png")
    plot_topk(test, res["chance"], fig_dir / "test_topk_curve.png")
    plot_f1_by_country(test, fig_dir / "macro_f1_by_country.png")
    plot_precision_recall(test, fig_dir / "precision_vs_recall.png")
    plot_val_by_epoch(res, fig_dir / "val_metrics_by_epoch.png")
    print(f"Wrote 5 figures to {fig_dir}")


if __name__ == "__main__":
    main()

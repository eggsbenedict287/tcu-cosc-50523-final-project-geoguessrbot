"""Sweep results slide material: test top-1 / top-5 / macro-F1 for the nine v2 sweep runs (B1-B8b).

Reads ``experiment_log.csv`` (the pipeline appends one row per run, with val AND test metrics) and writes
into ``--out``/figures:

    sweep_test_chart.png     horizontal bars of test top-1 (winner highlighted); top-5 and macro-F1 as text
    sweep_test_table.md      the same numbers as a markdown table, grouped by question (paste into slides)
    sweep_test_results.csv   the numbers, for a slide-table or spreadsheet

Test is NOT used to pick the winner (B8a was chosen on validation top-5); it is only reported here.

Usage (repo root):
    python scripts/plot_sweep_results.py --log docs/TT-efficient-net-b0/results/experiment_log.csv \
        --out docs/TT-efficient-net-b0
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

# run name -> (short id, what changed, question it answers); default B1 appears in every group.
RUNS = {
    "effb0v2_B1_default":   ("B1",  "default (lr 3e-4)",       "baseline"),
    "effb0v2_B2_lr1e-4":    ("B2",  "lr 1e-4",                 "learning rate"),
    "effb0v2_B3_lr1e-3":    ("B3",  "lr 1e-3",                 "learning rate"),
    "effb0v2_B8a_lr2e-3":   ("B8a", "lr 2e-3 (winner)",        "learning rate"),
    "effb0v2_B8b_lr3e-3":   ("B8b", "lr 3e-3",                 "learning rate"),
    "effb0v2_B4_headonly":  ("B4",  "head only (freeze all)",  "freezing"),
    "effb0v2_B5_partial":   ("B5",  "partial freeze",          "freezing"),
    "effb0v2_B6_strongaug": ("B6",  "strong augmentation",     "augmentation"),
    "effb0v2_B7_scratch":   ("B7",  "from scratch (no ImageNet)", "pretraining"),
}
WINNER = "B8a"


def load(log: Path) -> list[dict]:
    rows = {r["run_name"]: r for r in csv.DictReader(log.open())}
    out = []
    for name, (rid, change, question) in RUNS.items():
        r = rows[name]
        out.append({"id": rid, "change": change, "question": question,
                    "top1": 100 * float(r["test_top1"]), "top5": 100 * float(r["test_top5"]),
                    "f1": float(r["test_macro_f1"])})
    return out


def plot(rows: list[dict], path: Path) -> None:
    rows = sorted(rows, key=lambda r: r["top1"])  # lowest at the bottom, best on top
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = range(len(rows))
    ax.barh(y, [r["top1"] for r in rows], height=0.62,
            color=[ORANGE if r["id"] == WINNER else BLUE for r in rows])
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{r['id']}  {r['change']}" for r in rows])
    for i, r in enumerate(rows):
        ax.text(r["top1"] + 1, i, f"{r['top1']:.1f}%", va="center", fontsize=11, fontweight="bold", color=INK)
        ax.text(r["top1"] + 9.5, i, f"top-5 {r['top5']:.1f}%  ·  macro-F1 {r['f1']:.3f}", va="center",
                fontsize=9.5, color=INK2)
    ax.axvline(100 / 111, color=INK2, ls=":", lw=1.2)
    ax.text(100 / 111 + 0.6, len(rows) - 0.45, "chance 0.9%", color=INK2, fontsize=9, va="bottom")
    ax.set(xlim=(0, 118), xlabel="test top-1 accuracy (%)",
           title="Sweep results: test top-1 accuracy")
    ax.xaxis.set_ticks(range(0, 101, 20))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "160px, 8 epochs, 300 train images per country. Winner chosen on validation top-5; test shown for "
             "reporting. One seed per config: gaps under ~0.5 points are noise.", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_table(rows: list[dict], md_path: Path, csv_path: Path) -> None:
    order = ["baseline", "learning rate", "freezing", "augmentation", "pretraining"]
    ordered = sorted(rows, key=lambda r: (order.index(r["question"]), r["top1"]))
    lines = ["| Question | Run | Change | Test top-1 | Test top-5 | Test macro-F1 |", "|---|---|---|---|---|---|"]
    for r in ordered:
        lines.append(f"| {r['question']} | {r['id']} | {r['change']} | {r['top1']:.1f}% | {r['top5']:.1f}% | {r['f1']:.3f} |")
    md_path.write_text("\n".join(lines) + "\n")
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "run", "change", "test_top1_pct", "test_top5_pct", "test_macro_f1"])
        for r in ordered:
            w.writerow([r["question"], r["id"], r["change"], f"{r['top1']:.2f}", f"{r['top5']:.2f}", f"{r['f1']:.4f}"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="path to experiment_log.csv")
    ap.add_argument("--out", required=True, help="output directory (figures/ is created inside)")
    args = ap.parse_args()

    rows = load(Path(args.log))
    fig_dir = Path(args.out) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot(rows, fig_dir / "sweep_test_chart.png")
    write_table(rows, fig_dir / "sweep_test_table.md", fig_dir / "sweep_test_results.csv")
    print(f"Wrote sweep_test_chart.png, sweep_test_table.md, sweep_test_results.csv to {fig_dir}")


if __name__ == "__main__":
    main()

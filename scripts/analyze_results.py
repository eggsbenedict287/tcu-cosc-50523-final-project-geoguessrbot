"""Analyse one finished transfer-learning run (the results JSON written by run_pipeline.py).

Reads ``results/<backbone>/<run_name>.json`` and writes, into ``--out``:

    figures/training_curves.png    loss and val accuracy per epoch
    figures/topk_curve.png         top-k accuracy for k = 1..10 (val and test)
    figures/confusion_matrix.png   111x111, row-normalised, countries grouped by continent
    figures/continent_confusion.png  the same matrix collapsed to continents
    figures/per_class_f1.png       F1 of every country, sorted
    analysis.md                    tables: headline metrics, most-confused pairs, best/worst
                                   countries, continent error structure, small countries and a
                                   check of the written predictions (prediction.md)

Usage (repo root, works on a laptop or in Colab; needs numpy + matplotlib only):

    python scripts/analyze_results.py --results docs/TT-efficient-net-b0/results/effb0_FINAL.json \
        --out docs/TT-efficient-net-b0

Confusion-matrix convention: ``cm[i][j]`` = number of images whose TRUE country is i that the
model PREDICTED as j. Row sums are the per-country support, so the diagonal / row sum is
that country's recall.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (Colab / headless)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Continent of every country code in the dataset (used to group the confusion matrix).
# Transcontinental countries are assigned to one continent (RU -> Europe, TR -> Asia).
CONTINENT = {
    "AD": "Europe", "AE": "Asia", "AL": "Europe", "AR": "S. America", "AS": "Oceania",
    "AT": "Europe", "AU": "Oceania", "AX": "Europe", "BD": "Asia", "BE": "Europe",
    "BG": "Europe", "BM": "N. America", "BO": "S. America", "BR": "S. America", "BT": "Asia",
    "BW": "Africa", "CA": "N. America", "CC": "Oceania", "CH": "Europe", "CL": "S. America",
    "CO": "S. America", "CW": "N. America", "CX": "Oceania", "CZ": "Europe", "DE": "Europe",
    "DK": "Europe", "DO": "N. America", "EC": "S. America", "EE": "Europe", "ES": "Europe",
    "FI": "Europe", "FO": "Europe", "FR": "Europe", "GB": "Europe", "GH": "Africa",
    "GI": "Europe", "GL": "N. America", "GR": "Europe", "GT": "N. America", "GU": "Oceania",
    "HK": "Asia", "HR": "Europe", "HU": "Europe", "ID": "Asia", "IE": "Europe",
    "IL": "Asia", "IM": "Europe", "IN": "Asia", "IS": "Europe", "IT": "Europe",
    "JE": "Europe", "JO": "Asia", "JP": "Asia", "KE": "Africa", "KG": "Asia",
    "KH": "Asia", "KR": "Asia", "KZ": "Asia", "LA": "Asia", "LB": "Asia",
    "LI": "Europe", "LK": "Asia", "LS": "Africa", "LT": "Europe", "LU": "Europe",
    "LV": "Europe", "MC": "Europe", "ME": "Europe", "MK": "Europe", "MN": "Asia",
    "MO": "Asia", "MP": "Oceania", "MT": "Europe", "MX": "N. America", "MY": "Asia",
    "NA": "Africa", "NG": "Africa", "NL": "Europe", "NO": "Europe", "NP": "Asia",
    "NZ": "Oceania", "OM": "Asia", "PA": "N. America", "PE": "S. America", "PH": "Asia",
    "PL": "Europe", "PR": "N. America", "PT": "Europe", "QA": "Asia", "RO": "Europe",
    "RS": "Europe", "RU": "Europe", "RW": "Africa", "SE": "Europe", "SG": "Asia",
    "SI": "Europe", "SK": "Europe", "SM": "Europe", "SN": "Africa", "ST": "Africa",
    "SZ": "Africa", "TH": "Asia", "TN": "Africa", "TR": "Asia", "TW": "Asia",
    "UA": "Europe", "UG": "Africa", "US": "N. America", "UY": "S. America", "VI": "N. America",
    "VN": "Asia", "ZA": "Africa",
}
CONTINENT_ORDER = ["N. America", "S. America", "Europe", "Africa", "Asia", "Oceania"]

# What was written in docs/TT-efficient-net-b0/prediction.md BEFORE the runs.
PREDICTED_PAIRS = [("CA", "US"), ("AT", "CH"), ("IT", "MC")]
PREDICTED_EASY = ["ES", "IE", "BR"]
PREDICTED_HARD = ["MC", "LI", "PL"]
SMALL_COUNTRIES = ["BM", "CC", "MC", "GI"]  # 110-237 images in the whole dataset


def continent_of(code: str) -> str:
    return CONTINENT.get(code, "Other")


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- figures
def plot_training_curves(history: list[dict], best_epoch: int, path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="val loss")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    ax[1].plot(ep, [100 * h["val_top1"] for h in history], marker="o", label="val top-1")
    ax[1].plot(ep, [100 * h["val_top5"] for h in history], marker="o", label="val top-5")
    ax[1].set(xlabel="epoch", ylabel="accuracy (%)", title="Validation accuracy")
    for a in ax:
        a.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch ({best_epoch})")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_topk(res: dict, path: Path) -> None:
    ks = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(6, 4))
    for split, style in (("val", "o-"), ("test", "s--")):
        if res.get(split):
            ax.plot(ks, 100 * np.array(res[split]["topk_curve"]), style, label=split)
    ax.axhline(100 * res["chance"], color="gray", ls=":", label="chance (top-1)")
    ax.set(xlabel="k", ylabel="top-k accuracy (%)", title="Top-k accuracy", xticks=ks)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, countries: list[str], path: Path) -> list[int]:
    """Row-normalised confusion matrix with countries grouped by continent. Returns the order."""
    order = sorted(range(len(countries)),
                   key=lambda i: (CONTINENT_ORDER.index(continent_of(countries[i]))
                                  if continent_of(countries[i]) in CONTINENT_ORDER else 99,
                                  countries[i]))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    norm = norm[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(norm, cmap="magma_r", vmin=0, vmax=0.5)
    ticks = range(len(order))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([countries[i] for i in order], rotation=90, fontsize=5)
    ax.set_yticklabels([countries[i] for i in order], fontsize=5)
    # draw continent boundaries
    cont = [continent_of(countries[i]) for i in order]
    for k in range(1, len(cont)):
        if cont[k] != cont[k - 1]:
            ax.axhline(k - 0.5, color="cyan", lw=0.6)
            ax.axvline(k - 0.5, color="cyan", lw=0.6)
    ax.set(xlabel="predicted country", ylabel="true country",
           title="Confusion matrix (row-normalised, grouped by continent)")
    fig.colorbar(im, ax=ax, fraction=0.04, label="share of the true country's images")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return order


def continent_matrix(cm: np.ndarray, countries: list[str]) -> tuple[np.ndarray, list[str]]:
    conts = [c for c in CONTINENT_ORDER if any(continent_of(x) == c for x in countries)]
    idx = {c: i for i, c in enumerate(conts)}
    out = np.zeros((len(conts), len(conts)))
    for i, ci in enumerate(countries):
        for j, cj in enumerate(countries):
            if continent_of(ci) in idx and continent_of(cj) in idx:
                out[idx[continent_of(ci)], idx[continent_of(cj)]] += cm[i, j]
    return out, conts


def plot_continent(cm: np.ndarray, countries: list[str], path: Path) -> None:
    mat, conts = continent_matrix(cm, countries)
    norm = mat / np.maximum(mat.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(conts)))
    ax.set_yticks(range(len(conts)))
    ax.set_xticklabels(conts, rotation=45, ha="right")
    ax.set_yticklabels(conts)
    for i in range(len(conts)):
        for j in range(len(conts)):
            ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set(xlabel="predicted continent", ylabel="true continent",
           title="Continent-level confusion (% of row)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class_f1(per_class: dict, path: Path) -> None:
    items = sorted(((c, v["f1-score"]) for c, v in per_class.items()), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(items)), [v for _, v in items], color="#3b6fb6")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([c for c, _ in items], rotation=90, fontsize=6)
    ax.set(ylabel="F1", title="Per-country F1 (sorted)", xlim=(-1, len(items)))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- tables
def confusion_pairs(cm: np.ndarray, countries: list[str]) -> tuple[list, list]:
    """Directed errors (true -> predicted) and unordered pairs, both sorted by count."""
    support = cm.sum(1)
    n = len(countries)
    directed = [(countries[i], countries[j], int(cm[i, j]), cm[i, j] / max(support[i], 1))
                for i in range(n) for j in range(n) if i != j and cm[i, j] > 0]
    directed.sort(key=lambda t: -t[2])
    unordered = [(countries[i], countries[j], int(cm[i, j] + cm[j, i]),
                  int(cm[i, j]), int(cm[j, i]))
                 for i in range(n) for j in range(i + 1, n) if cm[i, j] + cm[j, i] > 0]
    unordered.sort(key=lambda t: -t[2])
    return directed, unordered


def predictions_check(cm, countries, per_class, unordered) -> str:
    code_ix = {c: i for i, c in enumerate(countries)}
    rank_of = {frozenset((a, b)): r + 1 for r, (a, b, *_rest) in enumerate(unordered)}
    out = ["### Pairs you expected to be confused", ""]
    rows = []
    for a, b in PREDICTED_PAIRS:
        if a not in code_ix or b not in code_ix:
            missing = [x for x in (a, b) if x not in code_ix]
            rows.append([f"{a} ↔ {b}", "n/a", "n/a", "n/a", f"{', '.join(missing)} is not in the dataset"])
            continue
        i, j = code_ix[a], code_ix[b]
        rows.append([f"{a} ↔ {b}", f"{int(cm[i, j])} ({pct(cm[i, j] / max(cm[i].sum(), 1))} of {a})",
                     f"{int(cm[j, i])} ({pct(cm[j, i] / max(cm[j].sum(), 1))} of {b})",
                     f"#{rank_of.get(frozenset((a, b)), '-')} of {len(unordered)}", ""])
    out.append(md_table(["Pair", "A predicted as B", "B predicted as A", "Rank (most confused)", "Note"], rows))

    def recall_table(codes: list[str], title: str) -> list[str]:
        ranked = sorted(per_class, key=lambda c: -per_class[c]["recall"])
        rows = []
        for c in codes:
            if c not in per_class:
                rows.append([c, "n/a", "n/a", "n/a", "not in the dataset"])
                continue
            v = per_class[c]
            rows.append([c, pct(v["recall"]), f"{v['f1-score']:.2f}", int(v["support"]),
                         f"#{ranked.index(c) + 1} of {len(ranked)} by recall"])
        return ["", f"### {title}", "", md_table(["Country", "Recall", "F1", "Test images", "Rank"], rows)]

    out += recall_table(PREDICTED_EASY, "Countries you expected to be easy")
    out += recall_table(PREDICTED_HARD, "Countries you expected to be hard")
    out += recall_table(SMALL_COUNTRIES, "Small countries (110-237 images in the full dataset)")
    return "\n".join(out)


def build_report(res: dict, split: str, order: list[int] | None,
                 check_predictions: bool = True) -> str:
    r = res[split]
    countries = res["countries"]
    cm = np.array(r["confusion_matrix"])
    per_class = r["per_class"]
    directed, unordered = confusion_pairs(cm, countries)
    support = cm.sum(1)

    L = [f"# Results analysis: {res['run_name']} ({split} set)", ""]
    cfg = res["config"]
    L += ["Auto-generated by `scripts/analyze_results.py`. Do not edit by hand; rerun the script.", "",
          "## Headline metrics", ""]
    rows = []
    for s in ("val", "test"):
        if res.get(s):
            m = res[s]
            rows.append([s, m["n_images"], pct(m["top1_acc"]), pct(m["top3_acc"]), pct(m["top5_acc"]),
                         pct(m["top10_acc"]), f"{m['macro_f1']:.3f}"])
    L += [md_table(["Split", "Images", "Top-1", "Top-3", "Top-5", "Top-10", "Macro-F1"], rows), "",
          f"Chance level: top-1 {pct(res['chance'])}, top-5 {pct(5 * res['chance'])}. "
          f"Best epoch (by val loss): {res['best_epoch']} of {len(res['history'])}. "
          f"Parameters: {res['params']['total'] / 1e6:.2f}M total, {res['params']['trainable'] / 1e6:.2f}M trainable.",
          "", "## Configuration", "", "```", json.dumps(cfg, indent=1), "```", ""]

    L += ["## Most confused country pairs", "",
          "Unordered pairs, counting errors in both directions (A→B plus B→A).", ""]
    L.append(md_table(["#", "Pair", "Total errors", "A→B", "B→A"],
                      [[k + 1, f"{a} ↔ {b}", t, ab, ba] for k, (a, b, t, ab, ba) in enumerate(unordered[:15])]))
    L += ["", "## Most common single mistakes (true → predicted)", ""]
    L.append(md_table(["#", "True", "Predicted as", "Images", "Share of true country"],
                      [[k + 1, a, b, n, pct(f)] for k, (a, b, n, f) in enumerate(directed[:15])]))

    by_f1 = sorted(per_class.items(), key=lambda kv: kv[1]["f1-score"])
    def class_rows(items):
        return [[c, f"{v['f1-score']:.2f}", pct(v["recall"]), pct(v["precision"]), int(v["support"])]
                for c, v in items]
    L += ["", "## Easiest and hardest countries (by F1)", "", "**Easiest 10**", "",
          md_table(["Country", "F1", "Recall", "Precision", "Test images"], class_rows(by_f1[::-1][:10])),
          "", "**Hardest 10**", "",
          md_table(["Country", "F1", "Recall", "Precision", "Test images"], class_rows(by_f1[:10]))]

    # continent structure
    conts = np.array([continent_of(c) for c in countries])
    errors = [(i, j) for i in range(len(countries)) for j in range(len(countries))
              if i != j and cm[i, j] > 0]
    total_err = sum(cm[i, j] for i, j in errors)
    same = sum(cm[i, j] for i, j in errors if conts[i] == conts[j])
    mat, cont_names = continent_matrix(cm, countries)
    cont_acc = [[c, int(mat[k].sum()), pct(mat[k, k] / max(mat[k].sum(), 1))] for k, c in enumerate(cont_names)]
    L += ["", "## Continent-level structure", "",
          f"**{pct(same / max(total_err, 1))} of all mistakes stay inside the true country's continent** "
          f"({int(same)} of {int(total_err)}).", "",
          "Share of images predicted on the correct continent:", "",
          md_table(["Continent", "Test images", "Correct continent"], cont_acc)]

    if check_predictions:
        L += ["", "## Check against the written predictions", "",
              predictions_check(cm, countries, per_class, unordered)]

    L += ["", "## Figures", ""] + [f"![{n}](figures/{f})" for n, f in [
        ("training curves", "training_curves.png"), ("top-k accuracy", "topk_curve.png"),
        ("confusion matrix", "confusion_matrix.png"), ("continent confusion", "continent_confusion.png"),
        ("per-class F1", "per_class_f1.png")]]
    L += [""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="path to <run_name>.json")
    ap.add_argument("--out", required=True, help="output directory (figures/ and analysis.md go here)")
    ap.add_argument("--split", default="test", choices=["val", "test"],
                    help="which split to analyse (default: test; falls back to val if test is missing)")
    ap.add_argument("--no-predictions-check", dest="check_predictions", action="store_false",
                    help="omit the 'Check against the written predictions' section (its expected "
                         "pairs/countries are hard-coded from docs/TT-efficient-net-b0/prediction.md)")
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    split = args.split if res.get(args.split) else "val"
    if split != args.split:
        print(f"'{args.split}' not in the results file, using '{split}'.")

    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(res[split]["confusion_matrix"])

    plot_training_curves(res["history"], res["best_epoch"], fig_dir / "training_curves.png")
    plot_topk(res, fig_dir / "topk_curve.png")
    order = plot_confusion(cm, res["countries"], fig_dir / "confusion_matrix.png")
    plot_continent(cm, res["countries"], fig_dir / "continent_confusion.png")
    plot_per_class_f1(res[split]["per_class"], fig_dir / "per_class_f1.png")

    # utf-8 explicitly: the report contains ↔ and →, which Windows' default encoding cannot write.
    (out / "analysis.md").write_text(build_report(res, split, order, args.check_predictions),
                                     encoding="utf-8")
    print(f"Wrote {out / 'analysis.md'} and 5 figures in {fig_dir}")


if __name__ == "__main__":
    main()

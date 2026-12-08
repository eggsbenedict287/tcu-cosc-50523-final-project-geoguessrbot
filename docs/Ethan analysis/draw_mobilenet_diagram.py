"""Render a color-coded MobileNetV3-Large block diagram using matplotlib.

Usage (from repo root):
    python docs/draw_mobilenet_diagram.py
    python docs/draw_mobilenet_diagram.py --format png --image-size 160
"""
import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

# (label, color, width, group_name)
BACKBONE_ROWS = [
    ("Conv 3x3, HS",       "#d9ead3", 0.50, "Stem (16 ch)"),
    ("InvRes 3x3, RE",     "#f3f3f3", 0.50, "Stage 1 (16 ch)"),
    ("InvRes 3x3, RE",     "#f4cccc", 0.54, "Stage 2 (24 ch)"),
    ("InvRes 3x3, RE",     "#f4cccc", 0.54, "Stage 2 (24 ch)"),
    ("InvRes 5x5, RE, SE", "#cfe2f3", 0.60, "Stage 3 (40 ch)"),
    ("InvRes 5x5, RE, SE", "#cfe2f3", 0.60, "Stage 3 (40 ch)"),
    ("InvRes 5x5, RE, SE", "#cfe2f3", 0.60, "Stage 3 (40 ch)"),
    ("InvRes 3x3, HS",     "#fff2cc", 0.66, "Stage 4 (80 ch)"),
    ("InvRes 3x3, HS",     "#fff2cc", 0.66, "Stage 4 (80 ch)"),
    # --- freeze partial boundary after features[8] (index 8) ---
    ("InvRes 3x3, HS",     "#fff2cc", 0.66, "Stage 4 (80 ch)"),
    ("InvRes 3x3, HS",     "#fff2cc", 0.66, "Stage 4 (80 ch)"),
    ("InvRes 3x3, HS, SE", "#d0e0e3", 0.72, "Stage 5 (112 ch)"),
    ("InvRes 3x3, HS, SE", "#d0e0e3", 0.72, "Stage 5 (112 ch)"),
    ("InvRes 5x5, HS, SE", "#d9d2e9", 0.78, "Stage 6 (160 ch)"),
    ("InvRes 5x5, HS, SE", "#d9d2e9", 0.78, "Stage 6 (160 ch)"),
    ("InvRes 5x5, HS, SE", "#d9d2e9", 0.78, "Stage 6 (160 ch)"),
    ("Conv 1x1, HS",       "#fce5cd", 0.68, "Head Conv (960 ch)"),
]


def draw_bracket(ax, x: float, y_top: float, y_bot: float, label: str, color: str = "#444444") -> None:
    tick = 0.015
    mid_y = (y_top + y_bot) / 2
    ax.plot([x, x + tick, x + tick, x], [y_top, y_top, y_bot, y_bot], color=color, lw=1.3)
    ax.text(x + tick + 0.015, mid_y, label, va="center", ha="left", fontsize=9, color=color, fontweight="medium")


def render_diagram(
    out_path: Path, image_size: int = 224, num_classes: int = 111, dropout: float = 0.3, dpi: int = 600
) -> None:
    head_rows = [
        "Global Avg Pool (960)",
        "Linear (960 → 1280) + HardSwish",
        f"Dropout ({dropout})",
        f"Linear (1280 → {num_classes})",
        f"Softmax ({num_classes} Countries)",
    ]

    n_bb = len(BACKBONE_ROWS)
    row_h = 0.36
    gap = 0.11
    step = row_h + gap

    fig, ax = plt.subplots(figsize=(6.8, 12.2), dpi=dpi)
    ax.set_xlim(0, 1.32)

    y_cursor = 11.2
    cx = 0.45

    ax.text(cx, y_cursor + 0.48, "Input Image", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#222222")
    tri_top = patches.Polygon([[cx - 0.03, y_cursor + 0.25], [cx + 0.03, y_cursor + 0.25], [cx, y_cursor + 0.08]],
                              closed=True, facecolor="#2b8cbe", edgecolor="none")
    ax.add_patch(tri_top)

    row_ys = []
    for idx, (label, color, width, group) in enumerate(BACKBONE_ROWS):
        y_bot = y_cursor - row_h
        rect = patches.FancyBboxPatch(
            (cx - width / 2, y_bot), width, row_h,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor=color, edgecolor="none",
        )
        ax.add_patch(rect)
        ax.text(cx, y_bot + row_h / 2, label, ha="center", va="center", fontsize=8.5, color="#1a1a1a")
        row_ys.append((y_bot + row_h, y_bot, group))

        if idx == 8:
            div_y = y_bot - gap / 2 - 0.03
            ax.plot([0.02, 0.90], [div_y, div_y], color="#3b6ea5", lw=1.4, ls="--")
            ax.text(0.02, div_y + 0.05, "Partial Freeze Threshold",
                    fontsize=7.5, color="#3b6ea5", va="bottom", ha="left", fontweight="bold")
            y_cursor -= 0.06

        y_cursor -= step

    bracket_x = 0.88
    i = 0
    while i < n_bb:
        g = row_ys[i][2]
        j = i
        while j + 1 < n_bb and row_ys[j + 1][2] == g:
            j += 1
        draw_bracket(ax, bracket_x, row_ys[i][0] - 0.02, row_ys[j][1] + 0.02, g)
        i = j + 1

    head_div_y = y_cursor + gap / 2 - 0.03
    ax.plot([0.02, 0.90], [head_div_y, head_div_y], color="#3b6ea5", lw=1.5)
    tri_head = patches.Polygon([[cx - 0.03, head_div_y - 0.02], [cx + 0.03, head_div_y - 0.02], [cx, head_div_y - 0.18]],
                               closed=True, facecolor="#2b8cbe", edgecolor="none")
    ax.add_patch(tri_head)
    y_cursor -= 0.22

    head_w = 0.68
    head_h = 0.42
    for label in head_rows:
        y_bot = y_cursor - head_h
        rect = patches.FancyBboxPatch(
            (cx - head_w / 2, y_bot), head_w, head_h,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor="#4f81bd", edgecolor="#1f3864", linewidth=2.2,
        )
        ax.add_patch(rect)
        ax.text(cx, y_bot + head_h / 2, label, ha="center", va="center",
                fontsize=10, fontweight="bold", color="#ffffff")
        y_cursor -= (head_h + 0.14)

    ax.set_ylim(y_cursor - 0.1, 11.9)
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-classes", type=int, default=111)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    p.add_argument("--dpi", type=int, default=600, help="Output resolution for raster formats (e.g. png)")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = args.out or Path(__file__).resolve().parent / f"mobilenet_v3_large_diagram.{args.format}"
    render_diagram(out, args.image_size, args.num_classes, args.dropout, args.dpi)


if __name__ == "__main__":
    main()

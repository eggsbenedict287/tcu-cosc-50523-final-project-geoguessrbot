"""Draw the project's ResNet-18 (scripts/resnet18/model.py) layer by layer with torchview.

Shows every conv, batch norm, ReLU, pooling layer, residual add and the Dropout + Linear
country head, with tensor shapes for a 224px input. Writes a PNG and an SVG (sharp at any
zoom, better for the report).

Needs the Graphviz program as well as the Python packages: winget install Graphviz.Graphviz

Usage (repo root):
    .venv\\Scripts\\python.exe scripts\\draw_resnet18.py            # full detail
    .venv\\Scripts\\python.exe scripts\\draw_resnet18.py --simple   # one box per stage
    .venv\\Scripts\\python.exe scripts\\draw_resnet18.py --out docs/figures/my_name --image-size 160
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

from torchview import draw_graph

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from resnet18.model import ResNet18  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_OUT = REPO_ROOT / "docs" / "figures" / "resnet18_torchview"
GRAPHVIZ_BIN = Path(r"C:\Program Files\Graphviz\bin")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--simple", action="store_true",
                   help="Overview only: one box per stage (layer1-4) instead of every layer")
    p.add_argument("--out", type=Path, default=None,
                   help="Output path without extension (default docs/figures/resnet18_torchview[_simple])")
    p.add_argument("--num-classes", type=int, default=111)
    p.add_argument("--image-size", type=int, default=224)
    args = p.parse_args()
    if args.out is None:
        args.out = DEFAULT_OUT.with_name(DEFAULT_OUT.name + ("_simple" if args.simple else ""))

    # A fresh winget install only reaches PATH in new shells, so fall back to its default folder.
    if shutil.which("dot") is None and (GRAPHVIZ_BIN / "dot.exe").exists():
        os.environ["PATH"] = f"{GRAPHVIZ_BIN}{os.pathsep}{os.environ['PATH']}"

    # Weights don't change the structure, so skip the ImageNet download.
    model = ResNet18(num_classes=args.num_classes, pretrained=False).eval()
    graph = draw_graph(
        model,
        input_size=(1, 3, args.image_size, args.image_size),
        # Depth 2 = the torchvision ResNet's own children (stem layers, layer1-4, pool, head);
        # 10 opens every BasicBlock down to its individual layers and residual adds.
        depth=2 if args.simple else 10,
        expand_nested=not args.simple,
        graph_name=f"ResNet18 ({args.num_classes} countries)",
        device="cpu",
    )

    # torchview's default font (Linux Libertine) isn't on Windows; the default 96 dpi is too blurry.
    vg = graph.visual_graph
    vg.graph_attr.update(dpi="250", fontname="Arial")
    vg.node_attr.update(fontname="Arial")
    vg.edge_attr.update(fontname="Arial")

    if args.simple:
        # torchview shrinks graphs to fit 12 inches; the overview is small, so draw it full size.
        vg.graph_attr.pop("size", None)
        # torchview names nn.Sequential boxes after their class. In forward order they are the
        # four residual stages and our country head; give them readable names and drop the
        # "depth:N" tags, which only matter when the graph shows several levels.
        names = iter([f"layer{i}<BR/>(2 × BasicBlock)" for i in range(1, 5)]
                     + ["head<BR/>(Dropout → Linear)"])
        for i, line in enumerate(vg.body):
            if "Sequential<BR/>" in line:
                line = line.replace("Sequential", next(names), 1)
            vg.body[i] = re.sub(r"<BR/>depth:\d+", "", line)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "svg"):
        path = vg.render(filename=args.out.name, directory=args.out.parent, format=fmt, cleanup=True)
        print(f"Wrote {Path(path).relative_to(REPO_ROOT) if Path(path).is_relative_to(REPO_ROOT) else path}")


if __name__ == "__main__":
    main()

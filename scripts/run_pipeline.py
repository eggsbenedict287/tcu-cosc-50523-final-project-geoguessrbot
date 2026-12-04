"""General-purpose model pipeline runner.

Parses command-line arguments, indexes the dataset, builds train/val/test
splits, and dispatches to the selected model pipeline.

Currently supported models
--------------------------
  baseline           - single linear layer logistic regression (no hidden layers)
  expr1_gwtnet       - older v1 ResNet-18 style CNN trained from scratch
  resnet18           - pretrained torchvision ResNet-18
  efficientnet_b0    - pretrained torchvision EfficientNet-B0
  mobilenet_v3_large - pretrained torchvision MobileNetV3-Large

Usage examples (run from the repo root)
---------------------------------------
    python scripts/run_pipeline.py                           # baseline, 2 random countries
    python scripts/run_pipeline.py --countries FR JP
    python scripts/run_pipeline.py --num-classes 10
    python scripts/run_pipeline.py --list-countries
    python scripts/run_pipeline.py --model baseline --epochs 100
    python scripts/run_pipeline.py --model expr1_gwtnet --countries FR JP --image-size 320
    python scripts/run_pipeline.py --model mobilenet_v3_large --num-classes 111 \\
        --data-dir data/processed/streetview-256 --image-size 160 --epochs 8 \\
        --lr 3e-4 --weight-decay 0.05 --max-train-per-class 300 --run-name mnv3_B1_default
"""
import argparse
import sys
from pathlib import Path

import torch

# Put scripts/ on the path so sibling packages (common, baseline, expr1_gwtnet, etc.) are importable
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from baseline.pipeline import run_baseline_pipeline
from common.cnn_pipeline import FREEZE_MODES, run_cnn_pipeline
from common.preprocessing import check_leakage, index_dataset, select_countries, split_per_country
from common.seed import set_seed
from efficientnet_b0.model import EfficientNetB0
from expr1_gwtnet.model import GWTNet
from mobilenet_v3_large.model import MobileNetV3Large
from resnet18.model import ResNet18

REPO_ROOT = SCRIPTS_DIR.parent
DATA_DIR = REPO_ROOT / "data" / "raw" / "streetview-by-country"
RESULTS_DIR = REPO_ROOT / "results"
WEIGHTS_DIR = REPO_ROOT / "weights"

CNN_MODELS: dict[str, tuple[type, bool]] = {
    # model_name: (ModelClass, use_imagenet_stats)
    "expr1_gwtnet":       (GWTNet, False),
    "resnet18":           (ResNet18, True),
    "efficientnet_b0":    (EfficientNetB0, True),
    "mobilenet_v3_large": (MobileNetV3Large, True),
}
SUPPORTED_MODELS = ("baseline", *CNN_MODELS.keys())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # --- dataset & splits ---
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--countries", nargs="+", help="Country folder codes, e.g. FR JP")
    p.add_argument(
        "--num-classes", type=int, default=2,
        help="Number of countries when --countries is not given (nested subset via --split-seed)",
    )
    p.add_argument(
        "--max-train-per-class", "--max-per-class", dest="max_train_per_class",
        type=int, default=None,
        help="Cap training images per country (val/test are never capped)",
    )
    p.add_argument("--split-seed", type=int, default=42, help="Fixes country selection and train/val/test split")
    p.add_argument(
        "--leakage-check", action=argparse.BooleanOptionalAction, default=True,
        help="MD5-hash every image to confirm no file is in two splits",
    )
    p.add_argument("--image-size", type=int, default=640, help="Target square image size (SIZE×SIZE)")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--list-countries", action="store_true", help="Print countries and image counts, then exit")

    # --- shared training ---
    p.add_argument("--model", choices=SUPPORTED_MODELS, default="baseline", help="Which model pipeline to run")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4, help="L2 regularisation")
    p.add_argument("--patience", type=int, default=5, help="Early-stopping patience on monitored metric")
    p.add_argument(
        "--monitor", choices=("val_loss", "val_macro_f1"), default="val_loss",
        help="Validation metric used for best-checkpoint selection and early stopping",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2, help="DataLoader worker processes")

    # --- checkpoints & logging ---
    p.add_argument("--save-weights", action=argparse.BooleanOptionalAction, default=True,
                   help="Save the best weights as a PyTorch checkpoint")
    p.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR, help="Root folder for checkpoints")
    p.add_argument("--run-name", type=str, default=None, help="Custom run name (auto-built if omitted)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="Resume from <weights-dir>/<model>/<run>/last.pt if it exists")
    p.add_argument("--wandb", action="store_true", help="Log to Weights & Biases")
    p.add_argument("--wandb-project", type=str, default="geoguessr")
    p.add_argument("--notes", type=str, default="", help="Free-text note saved in experiment_log.csv")

    # --- CNN options ---
    p.add_argument("--dropout", type=float, default=0.3, help="[CNN] Dropout probability before the head")
    p.add_argument("--aug", choices=("basic", "strong"), default="basic", help="[CNN] Training augmentation strength")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                   help="[resnet18/efficientnet_b0/mobilenet_v3_large] Start from ImageNet weights (--no-pretrained = random init)")
    p.add_argument("--freeze", choices=FREEZE_MODES, default="none",
                   help="[resnet18/efficientnet_b0/mobilenet_v3_large] none = full; partial = early frozen; all = head only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_country = index_dataset(args.data_dir)
    if args.list_countries:
        for country, paths in by_country.items():
            print(f"{country:30s} {len(paths)}")
        print(f"{len(by_country)} countries, {sum(map(len, by_country.values()))} images")
        return

    if args.countries:
        missing = [c for c in args.countries if c not in by_country]
        if missing:
            raise SystemExit(f"Unknown countries {missing}. Use --list-countries to see valid names.")
        countries = list(args.countries)
    else:
        countries = select_countries(by_country, args.num_classes, args.split_seed)

    if len(countries) < 2:
        raise SystemExit("Need at least 2 countries.")
    print(f"Device: {device} | {len(countries)} countries: {countries}")

    splits = split_per_country(
        by_country, countries,
        args.val_frac, args.test_frac,
        args.max_train_per_class, args.split_seed,
    )
    for name, items in splits.items():
        print(f"  {name:5s}: {len(items)} images")

    if args.leakage_check:
        check_leakage(splits)

    if args.model == "baseline":
        run_baseline_pipeline(args, countries, splits, device, RESULTS_DIR, args.weights_dir)
    elif args.model in CNN_MODELS:
        model_cls, use_imagenet_stats = CNN_MODELS[args.model]
        run_cnn_pipeline(
            args, model_cls, args.model, countries, splits, device,
            RESULTS_DIR, args.weights_dir, use_imagenet_stats=use_imagenet_stats,
        )
    else:
        raise SystemExit(f"Unknown model '{args.model}'. Choices: {SUPPORTED_MODELS}")


if __name__ == "__main__":
    main()

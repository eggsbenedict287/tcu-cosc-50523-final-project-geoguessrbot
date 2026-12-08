"""Run the B1-B10 hyperparameter sweep back to back (e.g. overnight) and analyse every run.

Each run changes ONE thing from B1 (agreed in the Dec 3 team meeting):

    B1 default     reference config (below)
    B2 lr1e-4      --lr 1e-4
    B3 lr1e-3      --lr 1e-3
    B4 headonly    --freeze all --lr 1e-3   (only the new head trains)
    B5 partial     --freeze partial         (early layers frozen)
    B6 strongaug   --aug strong
    B7 scratch     --no-pretrained          (same architecture, random init)
    B8 lr3e-3      --lr 3e-3
    B9 lr6e-3      --lr 6e-3
    B10 lr6e-3-strongaug  --lr 6e-3 --aug strong

Shared sweep settings: 111 countries, 300 training images per country, 160px, 8 epochs,
batch 128, patience 99 (the LR schedule always finishes), lr 3e-4, weight decay 0.05,
dropout 0.3, basic augmentation, no freezing, seed 42.

Everything is written at the repo root, wherever you launch this from:
    results/<model>/<run>.json             metrics (one per run)
    results/<model>/experiment_log.csv     one row per run
    results/<model>/logs/<run>.log         full console output of the run
    results/<model>/analysis/<run>/        analysis.md + figures from analyze_results.py
    weights/<model>/<run>/                 checkpoints (git-ignored)
    wandb/                                 local W&B files (git-ignored)

Safe to rerun: finished runs (results JSON exists) are skipped, an interrupted run resumes
from its last.pt, and a crashed run is reported but does not stop the rest of the sweep.

Usage (repo root):
    .venv\\Scripts\\python.exe scripts\\run_sweeps.py --dry-run       # print the commands only
    .venv\\Scripts\\python.exe scripts\\run_sweeps.py                 # all runs, 8 epochs
    .venv\\Scripts\\python.exe scripts\\run_sweeps.py --epochs 25     # all runs, 25 epochs (names end _e25)
    .venv\\Scripts\\python.exe scripts\\run_sweeps.py --only B7 B8    # a subset
    .venv\\Scripts\\python.exe scripts\\run_sweeps.py --model efficientnet_b0

    # Full run: B10 config, 80 epochs, 600 images per country, 224px (~9-10 h on an RTX 2070)
    .venv\\Scripts\\python.exe scripts\\run_sweeps.py --only B10 --epochs 80 --max-train-per-class 600 --image-size 224

--epochs, --max-train-per-class and --image-size default to the sweep values above; any other
value is added to the run name (e.g. _e80_n600_px224) so finished runs are never overwritten.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

PREFIX = {"resnet18": "rn18", "efficientnet_b0": "effb0", "mobilenet_v3_large": "mnv3"}

BASE_FLAGS = [
    "--num-classes", "111", "--batch-size", "128", "--patience", "99",
    "--lr", "3e-4", "--weight-decay", "0.05", "--dropout", "0.3",
    "--aug", "basic", "--freeze", "none", "--seed", "42",
]

# (id, short name, flags that override BASE_FLAGS). argparse keeps the last value of a
# repeated flag, so the overrides are simply appended after the base flags.
SWEEP = [
    ("B1", "default", []),
    ("B2", "lr1e-4", ["--lr", "1e-4"]),
    ("B3", "lr1e-3", ["--lr", "1e-3"]),
    ("B4", "headonly", ["--freeze", "all", "--lr", "1e-3"]),
    ("B5", "partial", ["--freeze", "partial"]),
    ("B6", "strongaug", ["--aug", "strong"]),
    ("B7", "scratch", ["--no-pretrained"]),
    ("B8", "lr3e-3", ["--lr", "3e-3"]),
    ("B9", "lr6e-3", ["--lr", "6e-3"]),
    ("B10", "lr6e-3-strongaug", ["--lr", "6e-3", "--aug", "strong"]),
]

# Agreed sweep values for the settings that can be changed from the command line. A run that
# uses a different value gets a suffix (_e<epochs>, _n<per class>, _px<size>) on its name, so
# it never collides with (or gets skipped because of) a finished run at the default values.
DEFAULT_EPOCHS = 8
DEFAULT_PER_CLASS = 300
DEFAULT_IMAGE_SIZE = 160

# --smoke: a tiny 1-epoch run to check the whole chain (training, W&B, analysis) end to end.
SMOKE_FLAGS = ["--num-classes", "10", "--max-train-per-class", "20", "--epochs", "1"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(PREFIX), default="resnet18")
    p.add_argument("--project", default="geoguessr-sweeps-v2", help="W&B project for these runs")
    p.add_argument("--only", nargs="+", metavar="ID", help="Run only these ids, e.g. B3 B8")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                   help=f"Epochs per run (default {DEFAULT_EPOCHS}); other values add _e<N> to run names")
    p.add_argument("--max-train-per-class", type=int, default=DEFAULT_PER_CLASS,
                   help=f"Training images per country (default {DEFAULT_PER_CLASS}); other values add _n<N>")
    p.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE,
                   help=f"CNN input size in px (default {DEFAULT_IMAGE_SIZE}); other values add _px<N>")
    p.add_argument("--workers", type=int, default=6, help="DataLoader worker processes")
    p.add_argument("--no-wandb", dest="wandb", action="store_false", help="Do not log to W&B")
    p.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    p.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def run_streaming(cmd: list[str], log_path: Path, env: dict) -> int:
    """Run *cmd* from the repo root, echoing its output to the console and to *log_path*."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        return proc.wait()


def analyse(results_json: Path, out_dir: Path, log_path: Path, env: dict) -> bool:
    cmd = [sys.executable, "scripts/analyze_results.py", "--results", str(results_json),
           "--out", str(out_dir), "--no-predictions-check"]
    return run_streaming(cmd, log_path, env) == 0


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    runs = SWEEP
    if args.only:
        wanted = {r.upper() for r in args.only}
        unknown = wanted - {rid for rid, _, _ in SWEEP}
        if unknown:
            raise SystemExit(f"Unknown run ids {sorted(unknown)}. Choices: {[r for r, _, _ in SWEEP]}")
        runs = [r for r in SWEEP if r[0] in wanted]
    elif args.smoke:
        runs = SWEEP[:1]

    prefix = ("smoke_" if args.smoke else "") + PREFIX[args.model]
    project = args.project + ("-smoke" if args.smoke else "")
    model_dir = RESULTS_DIR / args.model

    # Children write W&B files to <repo>/wandb and stream their output unbuffered.
    env = {**os.environ, "WANDB_DIR": str(REPO_ROOT), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}

    summary = []
    leakage_checked = False
    for rid, short, overrides in runs:
        suffix = "".join(
            f"_{tag}{value}" for tag, value, default in (
                ("e", args.epochs, DEFAULT_EPOCHS),
                ("n", args.max_train_per_class, DEFAULT_PER_CLASS),
                ("px", args.image_size, DEFAULT_IMAGE_SIZE),
            ) if value != default
        )
        run_name = f"{prefix}_{rid}_{short}{suffix}"
        results_json = model_dir / f"{run_name}.json"
        analysis_dir = model_dir / "analysis" / run_name
        log_path = model_dir / "logs" / f"{run_name}.log"

        cmd = [sys.executable, "scripts/run_pipeline.py", "--model", args.model,
               *BASE_FLAGS, "--epochs", str(args.epochs),
               "--max-train-per-class", str(args.max_train_per_class),
               "--image-size", str(args.image_size), *overrides, *(SMOKE_FLAGS if args.smoke else []),
               "--workers", str(args.workers), "--run-name", run_name,
               "--notes", f"{rid}: {' '.join(overrides) or 'reference config'}"]
        if args.wandb:
            cmd += ["--wandb", "--wandb-project", project]
        # Hashing the dataset once is enough: every run uses the same split (--split-seed).
        if leakage_checked:
            cmd.append("--no-leakage-check")

        print(f"\n{'=' * 100}\n{rid} {run_name}\n{' '.join(cmd)}\n{'=' * 100}", flush=True)
        if args.dry_run:
            leakage_checked = True
            continue

        start = time.time()
        if results_json.exists():
            print(f"Skipping training: {results_json.relative_to(REPO_ROOT)} already exists.")
            status = "skipped (done)"
        else:
            code = run_streaming(cmd, log_path, env)
            status = "ok" if code == 0 and results_json.exists() else f"FAILED (exit {code})"
            if code == 0:
                leakage_checked = True
        minutes = (time.time() - start) / 60

        if results_json.exists() and not (analysis_dir / "analysis.md").exists():
            if not analyse(results_json, analysis_dir, log_path, env):
                status += ", analysis FAILED"
        summary.append((rid, run_name, status, minutes, results_json))

    if args.dry_run:
        return

    print(f"\n{'=' * 100}\nSweep summary ({args.model}, W&B project '{project if args.wandb else 'off'}')\n")
    print(f"{'id':4s} {'run':36s} {'status':26s} {'min':>6s} {'val top1':>9s} {'val top5':>9s} {'val F1':>7s}")
    for rid, run_name, status, minutes, results_json in summary:
        top1 = top5 = f1 = ""
        if results_json.exists():
            val = json.loads(results_json.read_text(encoding="utf-8"))["val"]
            top1, top5, f1 = f"{val['top1_acc']:.4f}", f"{val['top5_acc']:.4f}", f"{val['macro_f1']:.4f}"
        print(f"{rid:4s} {run_name:36s} {status:26s} {minutes:6.1f} {top1:>9s} {top5:>9s} {f1:>7s}")
    print(f"\nResults: {model_dir}\nLogs:    {model_dir / 'logs'}\nAnalysis: {model_dir / 'analysis'}")


if __name__ == "__main__":
    main()

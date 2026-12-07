"""Shared CNN training, evaluation, and checkpointing pipeline.

Used by all 2D CNN models: ``expr1_gwtnet`` (from-scratch GWTNet) as well as
``resnet18``, ``efficientnet_b0``, and ``mobilenet_v3_large`` (pretrained torchvision CNNs).
"""
import csv
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.nn.modules.batchnorm import _BatchNorm

from common.checkpoint import build_run_name, save_checkpoint
from common.dataset import make_cnn_loader
from common.metrics import TOPK, compute_eval_metrics, macro_f1_score, topk_accuracy
from common.preprocessing import channel_stats
from common.trainer import run_cnn_epoch
from common.transforms import get_eval_transform, get_train_transform

FREEZE_MODES = ("none", "partial", "all")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

LOG_COLUMNS = [
    "run_name", "date", "model", "pretrained", "freeze", "num_classes", "train_per_class",
    "n_train", "img_size", "lr", "weight_decay", "batch_size",
    "epochs_planned", "epochs_run", "dropout", "aug",
    "seed", "split_seed", "best_epoch", "train_loss", "val_loss",
    "val_top1", "val_top3", "val_top5", "val_top10", "val_macro_f1",
    "test_top1", "test_top3", "test_top5", "test_top10", "test_macro_f1",
    "sec_per_epoch", "gpu", "params_total", "params_trainable", "notes",
]


def _in_prefixes(name: str, prefixes: tuple[str, ...]) -> bool:
    """True if parameter/module *name* is one of *prefixes* or lives inside one."""
    return any(name == p or name.startswith(p + ".") for p in prefixes)


class PretrainedBase(nn.Module):
    """Shared freeze + BatchNorm eval-mode logic for pretrained torchvision models."""

    HEAD_ATTR: str = ""
    EARLY_PREFIXES: tuple[str, ...] = ()

    def __init__(self, freeze: str = "none") -> None:
        super().__init__()
        if freeze not in FREEZE_MODES:
            raise ValueError(f"freeze must be one of {FREEZE_MODES}, got {freeze!r}")
        self.freeze_mode = freeze
        self._frozen_bn: list[_BatchNorm] = []

    def _apply_freeze(self) -> None:
        """Set ``requires_grad`` per freeze mode and track frozen BatchNorm layers."""
        head = (self.HEAD_ATTR,)
        for name, param in self.net.named_parameters():
            if self.freeze_mode == "none":
                param.requires_grad = True
            elif self.freeze_mode == "all":
                param.requires_grad = _in_prefixes(name, head)
            else:  # partial
                param.requires_grad = not _in_prefixes(name, self.EARLY_PREFIXES)

        self._frozen_bn = [
            m
            for m in self.net.modules()
            if isinstance(m, _BatchNorm) and not any(p.requires_grad for p in m.parameters())
        ]

    def train(self, mode: bool = True) -> "PretrainedBase":
        """Like ``nn.Module.train`` but keeps frozen BatchNorm layers in eval mode."""
        super().train(mode)
        if mode:
            for m in self._frozen_bn:
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def make_param_groups(model: nn.Module, lr: float, weight_decay: float) -> list[dict]:
    """Build AdamW parameter groups: decay vs. no decay (1-D biases and BatchNorm)."""
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1:
            no_decay.append(param)
        else:
            decay.append(param)

    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _append_log_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["run_name"] != row["run_name"]]
    rows.append({k: row.get(k, "") for k in LOG_COLUMNS})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_cnn_pipeline(
    args,
    model_cls: type[nn.Module],
    model_name: str,
    countries: list[str],
    splits: dict,
    device: torch.device,
    results_dir: Path,
    weights_dir: Path,
    use_imagenet_stats: bool = True,
) -> dict:
    """Train and evaluate any 2D CNN model (``expr1_gwtnet``, ``resnet18``, ``efficientnet_b0``, ``mobilenet_v3_large``)."""
    num_classes = len(countries)
    is_pretrained_backbone = issubclass(model_cls, PretrainedBase)
    pretrained = args.pretrained if is_pretrained_backbone else False
    freeze = args.freeze if is_pretrained_backbone else "none"

    hp = dict(
        cls=num_classes, px=args.image_size, lr=args.lr, bs=args.batch_size, wd=args.weight_decay,
        ep=args.epochs, drop=args.dropout, frz=freeze, aug=args.aug, seed=args.seed,
    )
    run_name = args.run_name or build_run_name(model_name, hp)
    run_dir = weights_dir / model_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {run_name}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- normalization: ImageNet stats for pretrained models, train-split stats for scratch ----
    if use_imagenet_stats:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        stat_tf = T.Compose([T.Resize((args.image_size, args.image_size)), T.ToTensor()])
        stat_loader = make_cnn_loader(
            splits["train"], stat_tf,
            batch_size=args.batch_size, num_workers=args.workers, seed=args.seed,
        )
        start = time.time()
        mean, std = channel_stats(stat_loader, device)
        print(f"Channel mean: {[f'{v:.4f}' for v in mean]}  std: {[f'{v:.4f}' for v in std]}  ({time.time() - start:.0f}s)")

    train_tf = get_train_transform(mean, std, image_size=args.image_size, aug=args.aug)
    eval_tf = get_eval_transform(mean, std, image_size=args.image_size)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, seed=args.seed)
    loaders = {
        "train": make_cnn_loader(splits["train"], train_tf, shuffle=True, **loader_kw),
        "val": make_cnn_loader(splits["val"], eval_tf, **loader_kw),
        "test": make_cnn_loader(splits["test"], eval_tf, **loader_kw),
    }

    # ---- model ----
    if is_pretrained_backbone:
        model_kwargs = dict(num_classes=num_classes, pretrained=pretrained, dropout=args.dropout, freeze=freeze)
    else:
        model_kwargs = dict(num_classes=num_classes, dropout=args.dropout)
    model = model_cls(**model_kwargs).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    total_params, trainable_params = count_parameters(model)
    print(f"{model_name}: {total_params / 1e6:.2f}M params, {trainable_params / 1e6:.2f}M trainable"
          f" (freeze={freeze}, pretrained={pretrained})")

    # ---- optimizer + OneCycleLR + loss ----
    optimizer = torch.optim.AdamW(make_param_groups(model, args.lr, args.weight_decay))
    steps_per_epoch = len(loaders["train"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in optimizer.param_groups],
        total_steps=args.epochs * steps_per_epoch, pct_start=0.15, anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, id=run_name, name=run_name,
                               group=model_name, config=config, resume="allow")

    # ---- resume from last.pt if present ----
    monitor = args.monitor
    minimize = monitor == "val_loss"
    state_path = run_dir / "last.pt"
    history, best_state, bad_epochs, best_epoch, finished = [], None, 0, 0, False
    best_val = float("inf") if minimize else float("-inf")
    start_epoch = 1
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        history, best_val, best_state = st["history"], st["best_val"], st["best_state"]
        bad_epochs, best_epoch, finished = st["bad_epochs"], st["best_epoch"], st["finished"]
        start_epoch = st["epoch"] + 1
        print(f"Resumed from {state_path} (finished epoch {st['epoch']}"
              f"{', run already complete' if finished else ''})")

    def save_state(epoch: int) -> None:
        _atomic_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler else None,
            "history": history, "best_val": best_val, "best_state": best_state,
            "bad_epochs": bad_epochs, "best_epoch": best_epoch, "epoch": epoch, "finished": finished,
        }, state_path)

    # ---- training loop ----
    epoch_times = []
    for epoch in range(start_epoch, args.epochs + 1):
        if finished:
            break
        start = time.time()
        train_loss, _, _ = run_cnn_epoch(model, loaders["train"], device, criterion, optimizer, scaler, scheduler)
        val_loss, val_probs, val_y = run_cnn_epoch(model, loaders["val"], device, criterion)
        val_top1 = topk_accuracy(val_probs, val_y, 1)
        val_top3 = topk_accuracy(val_probs, val_y, 3)
        val_top5 = topk_accuracy(val_probs, val_y, 5)
        val_top10 = topk_accuracy(val_probs, val_y, 10)
        val_macro_f1 = macro_f1_score(val_probs, val_y, num_classes)
        epoch_times.append(time.time() - start)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_top1": val_top1, "val_top3": val_top3, "val_top5": val_top5,
                        "val_top10": val_top10, "val_macro_f1": val_macro_f1,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": epoch_times[-1]})
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"
              f" | val top-1 {val_top1:.4f} | val top-3 {val_top3:.4f} | val top-5 {val_top5:.4f}"
              f" | val F1 {val_macro_f1:.4f} | {epoch_times[-1]:.0f}s")
        if wandb_run:
            wandb_run.log({k: v for k, v in history[-1].items() if k != "epoch"}, step=epoch)

        score = val_loss if minimize else val_macro_f1
        improved = (score < best_val) if minimize else (score > best_val)
        if improved:
            best_val, bad_epochs, best_epoch = score, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping (no {monitor} improvement for {args.patience} epochs)")
                finished = True
        finished = finished or epoch == args.epochs
        save_state(epoch)

    if best_state is None:
        raise SystemExit("No epochs were run, nothing to evaluate.")
    model.load_state_dict(best_state)

    # ---- final evaluation (val + test) ----
    val_loss, val_probs, val_y = run_cnn_epoch(model, loaders["val"], device, criterion)
    test_loss, test_probs, test_y = run_cnn_epoch(model, loaders["test"], device, criterion)
    results = {
        "model": model_name, "run_name": run_name, "config": config,
        "countries": countries, "chance": 1 / num_classes,
        "params": {"total": total_params, "trainable": trainable_params},
        "n_images": {k: len(v) for k, v in splits.items()},
        "best_epoch": best_epoch, "history": history,
        "channel_mean": mean, "channel_std": std,
        "val": compute_eval_metrics(val_loss, val_probs, val_y, countries),
        "test": compute_eval_metrics(test_loss, test_probs, test_y, countries),
    }

    val, test = results["val"], results["test"]
    print(f"\nVAL  ({val['n_images']} images) | top-1 {val['top1_acc']:.4f} | top-3 {val['top3_acc']:.4f}"
          f" | top-5 {val['top5_acc']:.4f} | top-10 {val['top10_acc']:.4f} | macro F1 {val['macro_f1']:.4f}"
          f" | chance {1 / num_classes:.4f}")
    print(f"TEST ({test['n_images']} images) | top-1 {test['top1_acc']:.4f} | top-3 {test['top3_acc']:.4f}"
          f" | top-5 {test['top5_acc']:.4f} | top-10 {test['top10_acc']:.4f} | macro F1 {test['macro_f1']:.4f}")

    # ---- save JSON, checkpoint, CSV log, and W&B summary ----
    out_dir = results_dir / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_name}.json").write_text(json.dumps(results, indent=2))
    print(f"Saved results to {out_dir / run_name}.json")

    if args.save_weights:
        keys = ("loss", "top1_acc", "top5_acc", "macro_f1")
        ckpt_kwargs = {**model_kwargs, "pretrained": False} if is_pretrained_backbone else model_kwargs
        ckpt = save_checkpoint(
            run_dir, model, model_name=model_name, model_kwargs=ckpt_kwargs,
            epoch=best_epoch, countries=countries, config=config,
            metrics={s: {k: results[s][k] for k in keys} for s in ("val", "test")},
            normalization={"mean": mean, "std": std},
        )
        print(f"Saved weights to {ckpt}")

    best = history[best_epoch - 1] if 0 < best_epoch <= len(history) else history[-1]
    row = {
        "run_name": run_name, "date": date.today().isoformat(), "model": model_name,
        "pretrained": pretrained, "freeze": freeze, "num_classes": num_classes,
        "train_per_class": args.max_train_per_class or "all", "n_train": len(splits["train"]),
        "img_size": args.image_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "epochs_planned": args.epochs, "epochs_run": len(history), "dropout": args.dropout,
        "aug": args.aug, "seed": args.seed, "split_seed": args.split_seed, "best_epoch": best_epoch,
        "train_loss": round(best["train_loss"], 4), "val_loss": round(val["loss"], 4),
        **{f"val_top{k}": round(val[f"top{k}_acc"], 4) for k in TOPK},
        "val_macro_f1": round(val["macro_f1"], 4),
        "sec_per_epoch": round(float(np.mean(epoch_times)), 1) if epoch_times else "",
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params_total": total_params, "params_trainable": trainable_params, "notes": args.notes,
        **{f"test_top{k}": round(test[f"top{k}_acc"], 4) for k in TOPK},
        "test_macro_f1": round(test["macro_f1"], 4),
    }
    _append_log_row(out_dir / "experiment_log.csv", row)

    if wandb_run:
        # Final metrics are re-evaluated on the best epoch, so they go under their own "final/"
        # keys; reusing the per-epoch names would overwrite the last charted value.
        summary = (
            {f"final/val_top{k}": val[f"top{k}_acc"] for k in TOPK}
            | {"final/val_macro_f1": val["macro_f1"], "final/val_loss": val["loss"]}
            | {f"final/test_top{k}": test[f"top{k}_acc"] for k in TOPK}
            | {"final/test_macro_f1": test["macro_f1"], "final/test_loss": test["loss"]}
            | {"best_epoch": best_epoch}
        )
        wandb_run.summary.update(summary)
        wandb_run.finish()
    return results

"""Training and evaluation pipeline for the logistic regression baseline."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report

from baseline.model import LogisticRegression
from baseline.trainer import run_baseline_epoch
from common.checkpoint import build_run_name, save_checkpoint
from common.dataset import make_flat_loader
from common.metrics import compute_eval_metrics, macro_f1_score, topk_accuracy
from common.preprocessing import pixel_stats


def run_baseline_pipeline(
    args,
    countries: list[str],
    splits: dict,
    device: torch.device,
    results_dir: Path,
    weights_dir: Path,
) -> dict:
    """Train and evaluate the logistic regression baseline."""
    num_classes = len(countries)
    loader_kwargs = dict(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=args.seed,
    )
    loaders = {
        "train": make_flat_loader(splits["train"], shuffle=True, **loader_kwargs),
        "val": make_flat_loader(splits["val"], **loader_kwargs),
        "test": make_flat_loader(splits["test"], **loader_kwargs),
    }

    # Per-feature standardisation using train statistics only (no leakage).
    start = time.time()
    mean, std = pixel_stats(make_flat_loader(splits["train"], **loader_kwargs), device)
    print(f"Computed train pixel statistics in {time.time() - start:.0f}s")

    model_kwargs = dict(in_features=mean.numel(), num_classes=num_classes)
    model = LogisticRegression(**model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    monitor = args.monitor
    minimize = monitor == "val_loss"
    history, best_state, bad_epochs, best_epoch = [], None, 0, 0
    best_val = float("inf") if minimize else float("-inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, _, _ = run_baseline_epoch(model, loaders["train"], mean, std, device, optimizer)
        val_loss, val_probs, val_y = run_baseline_epoch(model, loaders["val"], mean, std, device)
        val_acc = topk_accuracy(val_probs, val_y, 1)
        val_macro_f1 = macro_f1_score(val_probs, val_y, num_classes)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_macro_f1": val_macro_f1})
        print(
            f"epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"
            f" | val acc {val_acc:.4f} | val F1 {val_macro_f1:.4f} | {time.time() - start:.0f}s"
        )
        score = val_loss if minimize else val_macro_f1
        improved = (score < best_val) if minimize else (score > best_val)
        if improved:
            best_val, bad_epochs, best_epoch = score, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping (no {monitor} improvement for {args.patience} epochs)")
                break
    model.load_state_dict(best_state)

    val_loss, val_probs, val_y = run_baseline_epoch(model, loaders["val"], mean, std, device)
    test_loss, test_probs, test_y = run_baseline_epoch(model, loaders["test"], mean, std, device)
    results = {
        "model": "baseline_logreg",
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "countries": countries,
        "history": history,
        "majority_class_baseline": 1 / num_classes,
        "val": compute_eval_metrics(val_loss, val_probs, val_y, countries),
        "test": compute_eval_metrics(test_loss, test_probs, test_y, countries),
    }

    test = results["test"]
    print(
        f"\nTEST ({test['n_images']} images) | top-1 {test['top1_acc']:.4f}"
        f" | top-5 {test['top5_acc']:.4f}"
        f" | macro F1 {test['macro_f1']:.4f}"
        f" | chance {1 / num_classes:.4f}"
    )
    if num_classes <= 20:
        preds = test_probs.argmax(1).numpy()
        print(classification_report(test_y.numpy(), preds, labels=range(num_classes), target_names=countries, zero_division=0))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(np.array(test["confusion_matrix"]))

    out_dir = results_dir / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"logreg_{num_classes}cls_{args.image_size}px_seed{args.seed}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {out}")

    if args.save_weights:
        run_name = args.run_name or build_run_name(
            "logreg",
            dict(cls=num_classes, px=args.image_size, lr=args.lr, bs=args.batch_size,
                 wd=args.weight_decay, ep=args.epochs, seed=args.seed),
        )
        metric_keys = ("loss", "top1_acc", "top5_acc", "macro_f1")
        ckpt = save_checkpoint(
            weights_dir / "baseline" / run_name,
            model, model_name=results["model"], model_kwargs=model_kwargs,
            epoch=best_epoch, countries=countries, config=results["config"],
            metrics={s: {k: results[s][k] for k in metric_keys} for s in ("val", "test")},
            normalization={"mean": mean, "std": std},
        )
        print(f"Saved weights to {ckpt}")

    return results

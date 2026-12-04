"""Shared evaluation metrics used across all model pipelines."""
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

TOPK = (1, 3, 5, 10)


def topk_accuracy(probs: torch.Tensor, y: torch.Tensor, k: int) -> float:
    """Fraction of samples where the true label appears in the top-*k* predictions.

    Args:
        probs: Per-class probability tensor of shape ``(N, num_classes)``.
        y:     Ground-truth integer labels of shape ``(N,)``.
        k:     Number of top predictions to consider; clamped to ``num_classes``.

    Returns:
        Scalar accuracy in ``[0, 1]``.
    """
    k = min(k, probs.shape[1])
    return (probs.topk(k, dim=1).indices == y.unsqueeze(1)).any(dim=1).float().mean().item()


def macro_f1_score(probs: torch.Tensor, y: torch.Tensor, num_classes: int) -> float:
    """Unweighted macro-averaged F1 score across all classes."""
    preds = probs.argmax(1).numpy()
    return float(
        f1_score(y.numpy(), preds, labels=range(num_classes), average="macro", zero_division=0)
    )


def compute_eval_metrics(
    loss: float,
    probs: torch.Tensor,
    y: torch.Tensor,
    countries: list[str],
) -> dict:
    """Compute top-k accuracies, macro averages, per-class metrics, and confusion matrix."""
    num_classes = len(countries)
    preds = probs.argmax(1).numpy()
    report = classification_report(
        y.numpy(), preds,
        labels=range(num_classes),
        target_names=countries,
        output_dict=True,
        zero_division=0,
    )
    out = {"loss": loss, "n_images": len(y)}
    for k in TOPK:
        out[f"top{k}_acc"] = topk_accuracy(probs, y, k)
    out["topk_curve"] = [topk_accuracy(probs, y, k) for k in range(1, 11)]
    out["macro_precision"] = report["macro avg"]["precision"]
    out["macro_recall"] = report["macro avg"]["recall"]
    out["macro_f1"] = report["macro avg"]["f1-score"]
    out["per_class"] = {c: report[c] for c in countries}
    out["confusion_matrix"] = confusion_matrix(
        y.numpy(), preds, labels=range(num_classes)
    ).tolist()
    return out

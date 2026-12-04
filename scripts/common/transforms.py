"""Torchvision transform pipelines for CNN training and evaluation.

Train
-----
    Resize((image_size, image_size))
    ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)   [aug="basic"]
      or TrivialAugmentWide()                                           [aug="strong"]
    ToTensor + Normalize

Val / Test
----------
    Resize((image_size, image_size))
    ToTensor + Normalize

Normalization uses either ImageNet statistics (for transfer learning) or the
per-channel mean and std computed from the training split (see
:func:`~common.preprocessing.channel_stats`).
"""
import torchvision.transforms as T


def get_train_transform(
    mean: list[float],
    std: list[float],
    image_size: int = 224,
    aug: str = "basic",
) -> T.Compose:
    """Build the training augmentation pipeline.

    Args:
        mean:       Per-channel (R, G, B) mean in [0, 1].
        std:       Per-channel (R, G, B) std in [0, 1].
        image_size: Target square side length ``(image_size, image_size)``.
        aug:        ``"basic"`` (default): color jitter.
                    ``"strong"``: ``TrivialAugmentWide`` (one random augmentation op per image).

    Returns:
        A :class:`torchvision.transforms.Compose` pipeline.
    """
    ops: list = [T.Resize((image_size, image_size))]
    if aug == "strong":
        ops.append(T.TrivialAugmentWide())
    elif aug == "basic":
        ops.append(T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05))
    else:
        raise ValueError(f"aug must be 'basic' or 'strong', got {aug!r}")
    ops += [T.ToTensor(), T.Normalize(mean=mean, std=std)]
    return T.Compose(ops)


def get_eval_transform(
    mean: list[float],
    std: list[float],
    image_size: int = 224,
) -> T.Compose:
    """Build the validation / test transform (no augmentation).

    Args:
        mean:       Per-channel (R, G, B) mean in [0, 1].
        std:       Per-channel (R, G, B) std in [0, 1].
        image_size: Target square side length ``(image_size, image_size)``.

    Returns:
        A :class:`torchvision.transforms.Compose` pipeline.
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

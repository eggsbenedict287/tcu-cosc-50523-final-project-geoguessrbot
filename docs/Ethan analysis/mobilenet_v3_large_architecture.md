# MobileNetV3-Large Architecture (224x224, 111 classes)

Matches `torchvision.models.mobilenet_v3_large` (`width_mult = 1.0`) and `scripts/mobilenet_v3_large/model.py`.

## Layer-by-Layer Specification

| Layer | Block / Type | Kernel | Exp Ch | Channels | SE? | Activation | Stride | `--freeze partial` |
|---|---|---|---|---|---|---|---|---|
| `features[0]` | Conv2d + BN + HS | 3×3 | — | 3 → 16 | — | HardSwish | 2 | Frozen |
| `features[1]` | InvertedResidual | 3×3 | 16 | 16 → 16 | No | ReLU | 1 | Frozen |
| `features[2]` | InvertedResidual | 3×3 | 64 | 16 → 24 | No | ReLU | 2 | Frozen |
| `features[3]` | InvertedResidual | 3×3 | 72 | 24 → 24 | No | ReLU | 1 | Frozen |
| `features[4]` | InvertedResidual | 5×5 | 72 | 24 → 40 | Yes | ReLU | 2 | Frozen |
| `features[5]` | InvertedResidual | 5×5 | 120 | 40 → 40 | Yes | ReLU | 1 | Frozen |
| `features[6]` | InvertedResidual | 5×5 | 120 | 40 → 40 | Yes | ReLU | 1 | Frozen |
| `features[7]` | InvertedResidual | 3×3 | 240 | 40 → 80 | No | HardSwish | 2 | Frozen |
| `features[8]` | InvertedResidual | 3×3 | 200 | 80 → 80 | No | HardSwish | 1 | Frozen |
| `features[9]` | InvertedResidual | 3×3 | 184 | 80 → 80 | No | HardSwish | 1 | Trainable |
| `features[10]` | InvertedResidual | 3×3 | 184 | 80 → 80 | No | HardSwish | 1 | Trainable |
| `features[11]` | InvertedResidual | 3×3 | 480 | 80 → 112 | Yes | HardSwish | 1 | Trainable |
| `features[12]` | InvertedResidual | 3×3 | 672 | 112 → 112 | Yes | HardSwish | 1 | Trainable |
| `features[13]` | InvertedResidual | 5×5 | 672 | 112 → 160 | Yes | HardSwish | 2 | Trainable |
| `features[14]` | InvertedResidual | 5×5 | 960 | 160 → 160 | Yes | HardSwish | 1 | Trainable |
| `features[15]` | InvertedResidual | 5×5 | 960 | 160 → 160 | Yes | HardSwish | 1 | Trainable |
| `features[16]` | Conv2d + BN + HS | 1×1 | — | 160 → 960 | — | HardSwish | 1 | Trainable |
| `avgpool` | AdaptiveAvgPool2d(1) + Flatten | Global | — | 960×H×W → 960 | — | — | — | — *(no params)* |
| `classifier[0]` | Linear | — | — | 960 → 1280 | — | — | — | Trainable *(pretrained)* |
| `classifier[1]` | Hardswish | — | — | 1280 → 1280 | — | HardSwish | — | — *(no params)* |
| `classifier[2]` | Dropout (`p=0.3`) | — | — | 1280 → 1280 | — | — | — | — *(no params)* |
| `classifier[3]` | Linear | — | — | 1280 → 111 | — | — | — | Trainable *(new head)* |

## Architecture Diagram

```mermaid
flowchart TD
    input["Input Image (3 x 224 x 224)"]

    subgraph early["features[0..8] — Frozen in --freeze partial"]
        f0["features[0] Stem Conv2d+BN | 3x3 s2 | 3 -> 16 (HardSwish) | out 16x112x112"]
        f1["features[1] InvertedResidual | 3x3 s1 | 16 -> 16 (exp 16, ReLU) | out 16x112x112"]
        f2["features[2] InvertedResidual | 3x3 s2 | 16 -> 24 (exp 64, ReLU) | out 24x56x56"]
        f3["features[3] InvertedResidual | 3x3 s1 | 24 -> 24 (exp 72, ReLU) | out 24x56x56"]
        f4["features[4] InvertedResidual | 5x5 s2 | 24 -> 40 (exp 72, ReLU, SE) | out 40x28x28"]
        f5["features[5] InvertedResidual | 5x5 s1 | 40 -> 40 (exp 120, ReLU, SE) | out 40x28x28"]
        f6["features[6] InvertedResidual | 5x5 s1 | 40 -> 40 (exp 120, ReLU, SE) | out 40x28x28"]
        f7["features[7] InvertedResidual | 3x3 s2 | 40 -> 80 (exp 240, HardSwish) | out 80x14x14"]
        f8["features[8] InvertedResidual | 3x3 s1 | 80 -> 80 (exp 200, HardSwish) | out 80x14x14"]
    end

    subgraph late["features[9..16] — Trainable in --freeze partial"]
        f9["features[9] InvertedResidual | 3x3 s1 | 80 -> 80 (exp 184, HardSwish) | out 80x14x14"]
        f10["features[10] InvertedResidual | 3x3 s1 | 80 -> 80 (exp 184, HardSwish) | out 80x14x14"]
        f11["features[11] InvertedResidual | 3x3 s1 | 80 -> 112 (exp 480, HardSwish, SE) | out 112x14x14"]
        f12["features[12] InvertedResidual | 3x3 s1 | 112 -> 112 (exp 672, HardSwish, SE) | out 112x14x14"]
        f13["features[13] InvertedResidual | 5x5 s2 | 112 -> 160 (exp 672, HardSwish, SE) | out 160x7x7"]
        f14["features[14] InvertedResidual | 5x5 s1 | 160 -> 160 (exp 960, HardSwish, SE) | out 160x7x7"]
        f15["features[15] InvertedResidual | 5x5 s1 | 160 -> 160 (exp 960, HardSwish, SE) | out 160x7x7"]
        f16["features[16] Conv2d 1x1+BN | 1x1 s1 | 160 -> 960 (HardSwish) | out 960x7x7"]
    end

    subgraph head["Pooling + Modified Classifier Head"]
        pool["AdaptiveAvgPool2d(1) + Flatten | 960x7x7 -> 960"]
        c0["classifier[0] Linear | 960 -> 1280"]
        c1["classifier[1] Hardswish"]
        c2["classifier[2] Dropout(p=0.3)"]
        c3["classifier[3] Linear | 1280 -> 111 country logits"]
    end

    input --> f0
    f0 --> f1
    f1 --> f2
    f2 --> f3
    f3 --> f4
    f4 --> f5
    f5 --> f6
    f6 --> f7
    f7 --> f8
    f8 --> f9
    f9 --> f10
    f10 --> f11
    f11 --> f12
    f12 --> f13
    f13 --> f14
    f14 --> f15
    f15 --> f16
    f16 --> pool
    pool --> c0
    c0 --> c1
    c1 --> c2
    c2 --> c3
```

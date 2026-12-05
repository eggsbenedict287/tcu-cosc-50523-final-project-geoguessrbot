# EfficientNet-B0: results (TT)

**Task:** predict the country (111 classes) from one Google Street View image.
**Model:** EfficientNet-B0, ImageNet-pretrained, new head `Dropout(0.3) → Linear(1280 → 111)`, 4.15M parameters.
**Tracking:** all runs are in W&B, project `tanner-temple-tcu/geoguessr`, run names starting `effb0v2_`.
**Related files:** [architecture](architecture.md) · [predictions made before the runs](prediction.md) · [error analysis](analysis.md)

## 1. Headline result

Final run `effb0v2_FINAL` (best epoch 9 of 13, chosen by val loss):

| Split | Images | Top-1 | Top-3 | Top-5 | Top-10 | Macro-F1 |
|---|---|---|---|---|---|---|
| Val | 16,090 | 74.5% | 89.2% | 93.8% | 97.2% | 0.746 |
| **Test** | 16,090 | **74.4%** | **88.8%** | **92.8%** | **96.9%** | **0.746** |

- Chance is 0.9% top-1 and 4.5% top-5, and the README target was 70% top-5.
- Val and test agree within 0.1 points on top-1 and macro-F1 (1.0 on top-5), so choosing the configuration on val did not noticeably inflate the result.
- **Main metric: top-1 accuracy**, reported together with top-5 and macro-F1. Val and test have about 150 images per country, so top-1 and macro-F1 are almost the same here.
- The pipeline evaluates the test set at the end of every run. We never used test numbers to choose anything: the sweep winner was chosen by val top-5, and checkpoints by val loss.

## 2. How the experiments were run

1. **Sweep (B1–B8):** one-factor-at-a-time tuning around a default configuration, on a cheaper setup so nine runs fit in a few hours.
2. **Final run:** the best sweep configuration (chosen by **val top-5**) retrained on the full training split at higher resolution, for up to 15 epochs with early stopping.

| | Sweep (B1–B8) | Final run (`effb0v2_FINAL`) |
|---|---|---|
| Training images | 300 per country (32,629 total) | All of the train split (75,089) |
| Input size | 160×160 | 224×224 |
| Epochs | 8 (early stopping off, patience 99) | up to 15, patience 4 (stopped after 13) |
| Val / test images | 16,090 / 16,090 (identical in every run) | same |

**Fixed in every run:** AdamW (no weight decay on biases and BatchNorm), weight decay 0.05, OneCycleLR (15% warmup then cosine decay; `--lr` is the peak), dropout 0.3, batch size 128, FP16 mixed precision, plain cross-entropy loss, seed 42, ImageNet weights (except B7), 2 data workers. Images are pre-resized once to 256×256 JPEG and resized to the input size when loaded (no crop, no horizontal flip, because driving side and text direction are geographic cues). The split is 70/15/15 within each country, with the same split seed in every run and no identical file in two splits (MD5 check).

**Hardware:** B1, B3, B7, B8a, B8b ran on a T4. B5, B2, B4, B6 and the final run ran on an L4, after the Colab session limit was reached. Accuracy does not depend on the GPU in any way that matters here, but the seconds-per-epoch column does, so timings are not comparable across rows.

## 3. Sweep results (val set, 8 epochs, at the saved epoch)

"Saved epoch" is the epoch with the lowest val loss inside each run.

| Run | Change from B1 | W&B run | Top-1 | Top-5 | Top-10 | Macro-F1 | Δ top-5 vs B1 | Saved epoch | Train loss | Val loss | Sec/epoch (GPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | default: lr 3e-4, full fine-tune, basic aug | `effb0v2_B1_default` | 63.6% | 87.6% | 94.1% | 0.635 | n/a | 8 | 0.545 | 1.318 | 221 (T4) |
| B2 | lr 1e-4 | `effb0v2_B2_lr1e-4` | 55.0% | 82.2% | 90.8% | 0.540 | −5.4 | 8 | 1.421 | 1.619 | 112 (L4) |
| B3 | lr 1e-3 | `effb0v2_B3_lr1e-3` | 65.0% | 88.5% | 94.7% | 0.651 | +1.0 | 5 | 0.657 | 1.288 | 216 (T4) |
| B4 | head only (`--freeze all`), lr 1e-3 | `effb0v2_B4_headonly` | 41.9% | 68.7% | 80.2% | 0.401 | −18.9 | 8 | 2.402 | 2.397 | 105 (L4) |
| B5 | partial freeze (stem + stages 1–4), lr 3e-4 | `effb0v2_B5_partial` | 62.3% | 86.9% | 93.7% | 0.622 | −0.7 | 8 | 0.503 | 1.375 | 130 (L4) |
| B6 | strong augmentation (TrivialAugmentWide), lr 3e-4 | `effb0v2_B6_strongaug` | 64.6% | 88.1% | 94.5% | 0.643 | +0.5 | 8 | 1.063 | 1.240 | 72 (L4) |
| B7 | **random init (`--no-pretrained`)**, lr 3e-4 | `effb0v2_B7_scratch` | 30.9% | 59.9% | 72.9% | 0.278 | −27.7 | 8 | 2.749 | 2.725 | 211 (T4) |
| **B8a** | **lr 2e-3** | `effb0v2_B8a_lr2e-3` | **66.0%** | **88.9%** | 95.0% | **0.664** | **+1.4** | 6 | 0.467 | 1.285 | 211 (T4) |
| B8b | lr 3e-3 | `effb0v2_B8b_lr3e-3` | 65.1% | 88.9% | 95.0% | 0.654 | +1.4 | 6 | 0.598 | 1.282 | 210 (T4) |

**Ranking by val top-5:** B8a ≈ B8b > B3 > B6 > B1 > B5 > B2 > B4 > B7 (B7 is a control, not a candidate). **B8a was selected for the final run** (B8b is tied with it to within 0.02 points; B8a has the lower learning rate).

Notes on reading the table:
- Each configuration was run **once** (seed 42). Differences of about 0.5 points or less (B8a vs B8b, B3 vs B6 vs B1 within a point) cannot be separated from run-to-run noise.
- Train loss is measured on augmented images with dropout active, so a train loss above the val loss (B4, B7) means those models are still underfit, not overfit.
- Train–val loss gap (val minus train, at the saved epoch): B1 0.77, B2 0.20, B3 0.63, B4 ≈0, B5 0.87, B6 0.18, B7 ≈0, B8a 0.82, B8b 0.68.

## 4. What each experiment tells us

- **Pretraining (B7):** training the same network from random weights, with the same data, lr and epochs, gave 59.9% val top-5 against 87.6% for the ImageNet-pretrained B1 (−27.7 points). Transfer learning is the single biggest factor in this project. Two caveats: B7 was still improving at epoch 8 and used B1's learning rate (a from-scratch network may prefer a higher one), so the gap is for this small budget, not a final verdict on from-scratch training.
- **Learning rate (B2, B1, B3, B8a, B8b):** val top-5 rose with the learning rate: 82.2% at 1e-4, 87.6% at 3e-4, 88.5% at 1e-3, and 88.9% at both 2e-3 and 3e-3. The gains flatten at 2e-3, so the best peak rate is about 2e-3 to 3e-3. The high rates reach their lowest val loss at epoch 5–6 and then overfit slightly (val loss rises while train loss keeps falling), so with only 8 epochs and 300 images per country they are close to their limit.
- **Freezing (B4, B5):** training only the head (B4) lost 18.9 points, so frozen ImageNet features alone are not enough, though they still reach 68.7% top-5 against 4.5% for chance. Freezing just the early layers (B5) cost 0.7 points, which is within noise. The frozen part holds few parameters (about 0.31M of 4.15M), so little changes.
- **Augmentation (B6):** TrivialAugmentWide raised val top-5 by 0.5 points (near noise) but the val loss was clearly lower (1.240 vs 1.318) and the train–val gap much smaller (0.18 vs 0.77), so it overfits less. It was tested only at lr 3e-4; combining it with the higher learning rate was not tested.
- **Speed:** the sweep was limited by CPU image decoding (2 cores), not the GPU, so epoch times mostly reflect the machine (T4 vs L4 runtimes), not the configuration.
- **Final run:** more data (75k vs 33k images), 224px input and up to 15 epochs raised val top-5 from 88.9% (B8a) to 93.8% and val top-1 from 66.0% to 74.5%. These three changes were made together, so we cannot say how much each contributed.

### Training the final run: checkpoint selection

Val loss reached its minimum at epoch 9 and early stopping ended the run at epoch 13, so the reported model is the epoch 9 one. Val accuracy kept rising after that while val loss rose (overconfident predictions, since the loss has no label smoothing):

| Epoch | Train loss | Val loss | Val top-1 | Val top-5 | Val macro-F1 |
|---|---|---|---|---|---|
| 9 (saved) | 0.402 | 0.936 | 74.5% | 93.8% | 0.746 |
| 13 (last) | 0.042 | 1.026 | 77.6% | 94.3% | 0.779 |

Selecting by val accuracy or macro-F1 (`--monitor val_macro_f1`) would have saved a later epoch and scored about 3 points higher on top-1. We kept the val-loss rule as pre-specified and report the epoch 9 numbers. This is a known trade-off of the rule, not a bug.

## 5. Error analysis (final model, test set)

Full tables and figures are in [analysis.md](analysis.md) and `figures/`.

- **Most confused pairs are neighbours:** Lithuania ↔ Latvia (57 errors), Spain ↔ Portugal (41), India ↔ Nepal (35), Canada ↔ USA (32), Austria ↔ Slovenia (31), Indonesia ↔ Philippines (31), Great Britain ↔ Ireland (30), Hungary ↔ Poland (28).
- **Attractor classes:** Indonesia absorbs Bangladesh, the Philippines and Thailand; Hungary absorbs Poland, Romania and Slovakia (the largest single mistakes in `analysis.md`).
- **70% of all mistakes stay within the true continent** (2,883 of 4,118). Share of images placed on the correct continent: Africa 94.8%, Europe 94.3%, Asia 93.6%, Oceania 92.9%, North America 85.3%, South America 81.7%.
- **Easiest countries** are visually distinctive territories and small states (US Virgin Islands, Macau, Cocos Islands, São Tomé, Qatar, Guam, Jordan, Botswana: F1 0.96–0.98). **Hardest** are large central and western European countries (Czechia F1 0.28, Italy 0.30, France 0.30, Slovakia 0.33, Spain 0.38, Poland 0.38).
- **Small countries (BM, CC, MC, GI) scored well,** not poorly: recall 71–100%. Their test sets are tiny (16–36 images), so these numbers are noisy.

## 6. Predictions vs results

The predictions in [prediction.md](prediction.md) were committed before any run. B7 and B8 had no written predictions.

| Item | Predicted | Actual | Correct? |
|---|---|---|---|
| B1 val top-5 | ~75% | 87.6% | No (12.6 too low) |
| B2 vs B1 | worse, −3 to −5 | −5.4 | Yes |
| B3 vs B1 | worse, −3 | +1.0 | **No** |
| B4 vs B1 | worse, −8 | −18.9 | Direction yes, size far off |
| B5 vs B1 | better, +6 | −0.7 | **No** (a tie) |
| B6 vs B1 | worse, −11 | +0.5 | **No** (and B6 as run has no crop, unlike what I assumed) |
| Ranking | B5 > B1 > B3 > B2 > B4 > B6 | B3 > B6 > B1 > B5 > B2 > B4 | No |
| Confused pair Canada ↔ USA | confused | #4 of 1,304 pairs | Yes |
| Confused pairs Italy ↔ Monaco; Switzerland ↔ Austria | confused | no Italy↔Monaco confusions; Switzerland is not in the dataset | No |
| Hard: Poland | hard | recall 41% (rank 105 of 111) | Yes |
| Hard: Monaco, Liechtenstein | hard | recall 71% and 94% | No |
| Easy: Spain, Ireland, Brazil | easy | recall 40% (rank 106), 63% (rank 82), 59% (rank 85) | No |
| Small countries much harder | harder | not harder | No |
| Mostly within-continent confusions | yes | 70% | Yes |

The two main misjudgements: the learning rate in the default configuration was too low, and freezing the early layers did not give the gain I expected.

## 7. Limitations

- **One seed per configuration.** Gaps of about 0.5 points or less are within noise, so the order of B8a, B8b and B3, and of B6 and B1, is not reliable.
- **Only 8 epochs in the sweep,** so slow-starting settings (lower learning rate, strong augmentation, random init) were handicapped. A longer sweep could change the ranking.
- **Augmentation and learning rate were not combined:** strong augmentation was only tried at lr 3e-4.
- **The random-init control (B7) used the same learning rate as B1,** which may be too low for training from scratch.
- **Config chosen on val.** The test set was never used for choices, but the sweep winner is selected on val.
- **Final-run changes are confounded:** more data, 224px and a longer schedule changed together.
- **Checkpoint rule:** the saved epoch is chosen by val loss, which scored about 3 points lower on top-1 than the last epoch (section 4).
- **Mixed hardware:** timings come from T4 and L4 runtimes and cannot be compared.
- **Small-country scores are noisy,** and near-duplicate images (same street, different photo) could be in both train and test. The leakage check only catches identical files.

## 8. Reproduce

Run from the repo root on a GPU (Colab). The sweep:

```
python scripts/run_pipeline.py --model efficientnet_b0 --data-dir data/processed/streetview-256 \
  --num-classes 111 --max-train-per-class 300 --image-size 160 --epochs 8 --batch-size 128 \
  --patience 99 --workers 2 --wandb --weight-decay 0.05 --dropout 0.3 --weights-dir <weights-dir> \
  --lr <LR> --aug <basic|strong> --freeze <none|partial|all> [--no-pretrained] --run-name <name>
```

The per-run flags are `--lr 3e-4 --aug basic --freeze none` for B1, `--lr 1e-4` for B2, `--lr 1e-3` for B3, `--lr 1e-3 --freeze all` for B4, `--freeze partial` for B5, `--aug strong` for B6, `--no-pretrained` for B7, `--lr 2e-3` for B8a and `--lr 3e-3` for B8b.

Final run:

```
python scripts/run_pipeline.py --model efficientnet_b0 --data-dir data/processed/streetview-256 \
  --num-classes 111 --image-size 224 --epochs 15 --batch-size 128 --patience 4 --workers 2 --wandb \
  --lr 2e-3 --aug basic --freeze none --weight-decay 0.05 --dropout 0.3 \
  --weights-dir <weights-dir> --run-name effb0v2_FINAL
```

Analysis (the results JSON is written by the run to `results/efficientnet_b0/` and is not committed):

```
python scripts/analyze_results.py --results results/efficientnet_b0/effb0v2_FINAL.json --out docs/TT-efficient-net-b0
```

## 9. Comparison with the other models (to add)

| Model | Params | Best sweep config | Val top-5 (sweep) | Final test top-1 | Final test top-5 | Test macro-F1 | Time per epoch |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (TT) | 4.15M | lr 2e-3, full fine-tune, basic aug | 88.9% | 74.4% | 92.8% | 0.746 | 339 s (L4, 224px) |
| ResNet-18 (EH) | 11.2M | *to fill* | | | | | |
| MobileNetV3-Large (EW) | 4.3M | *to fill* | | | | | |

---

> **Teammates (EH, EW):** add your findings in your own section below. Edit **only your own
> section and your own row in the table in section 9**, and run `git pull` first so edits to
> this file don't conflict. Use the same layout as sections 1-7 above (headline result, sweep
> table, what each experiment showed, limitations) so the three models are comparable.

## 10. ResNet-18 (EH)

*To fill in: headline val/test metrics, sweep table with W&B run names, takeaways.*

## 11. MobileNetV3-Large (EW)

*To fill in: headline val/test metrics, sweep table with W&B run names, takeaways.*

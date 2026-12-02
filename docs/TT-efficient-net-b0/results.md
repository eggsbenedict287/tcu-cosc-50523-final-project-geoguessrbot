# EfficientNet-B0: results (TT)

**Task:** predict the country (111 classes) from one Google Street View image.
**Model:** EfficientNet-B0, ImageNet-pretrained, new head `Dropout(0.3) → Linear(1280 → 111)`, 4.15M parameters.
**Tracking:** all runs are in W&B, project `tanner-temple-tcu/geoguessr` (run names below).
**Related files:** [architecture](architecture.md) · [predictions made before the runs](prediction.md) · [error analysis](analysis.md)

## 1. Headline result

| Split | Images | Top-1 | Top-3 | Top-5 | Top-10 | Macro-F1 |
|---|---|---|---|---|---|---|
| Val | 16,090 | 77.6% | 90.7% | 94.4% | 97.5% | 0.777 |
| **Test** | 16,090 | **77.6%** | **90.4%** | **94.2%** | **97.5%** | **0.779** |

- Chance is 0.9% top-1 and 4.5% top-5, and the README target was 70% top-5.
- Val and test agree within 0.2 points, so choosing the configuration on val did not noticeably inflate the result.
- The test set was evaluated exactly once, at the end of the final run (`effb0_FINAL`).

## 2. How the experiments were run

1. **Sweep (B1–B6):** one-factor-at-a-time tuning around a default configuration, on a cheaper setup so six runs fit in a few hours.
2. **Final run:** the best sweep configuration (chosen by **val top-5**) retrained on the full training split at higher resolution, then evaluated once on the test set.

| | Sweep (B1–B6) | Final run (`effb0_FINAL`) |
|---|---|---|
| Training images | 300 per country (32,629 total) | All of the train split (75,089) |
| Input size | 160px (resize 183, crop 160) | 224px (resize 256, crop 224) |
| Epochs | 8 (no early stopping) | 10 (early-stopping patience 4) |
| Val / test images | 16,090 / 16,090 (identical in every run) | same |
| Test set | not used | evaluated once |

**Fixed in every run:** AdamW (no weight decay on biases and BatchNorm), weight decay 0.05, OneCycleLR (15% warmup then cosine decay, `--lr` is the peak), dropout 0.3, label smoothing 0.1, batch size 128, FP16 mixed precision, no horizontal flip (driving side and text direction are geographic cues), seed 42, ImageNet weights, 2 data workers. Images are pre-resized once to 256×256 JPEG. The split is 70/15/15 within each country, with the same split seed in every run and no image shared between splits.

## 3. Sweep results (val set, after 8 epochs)

| Run | Change from B1 | W&B run | Top-1 | Top-5 | Top-10 | Macro-F1 | Δ top-5 vs B1 | Final train loss | Final val loss | Sec/epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | default: lr 3e-4, full fine-tune, basic aug | `effb0_B1_default` | 64.3% | 87.5% | 94.2% | 0.638 | n/a | 1.761 | 1.936 | ~220 |
| B2 | lr 1e-4 | `effb0_B2_lr1e-4` | 53.0% | 81.1% | 90.0% | 0.510 | −6.4 | 2.348 | 2.292 | ~221 |
| **B3** | **lr 1e-3** | `effb0_B3_lr1e-3` | **68.8%** | **90.2%** | 95.4% | **0.687** | **+2.7** | 1.430 | 1.792 | ~220 |
| B4 | head only (`--freeze all`), lr 1e-3 | `effb0_B4_headonly` | 40.5% | 67.9% | 79.4% | 0.384 | −19.6 | 3.036 | 2.904 | ~214 |
| B5 | partial freeze (stem + stages 1–4 frozen), lr 3e-4 | `effb0_B5_partial` | 62.8% | 86.8% | 93.5% | 0.621 | −0.7 | 1.815 | 1.986 | ~219 |
| B6 | strong augmentation, lr 3e-4 | `effb0_B6_strongaug` | 62.1% | 86.7% | 93.5% | 0.613 | −0.8 | 2.325 | 2.009 | ~145 |

**Ranking by val top-5:** B3 > B1 > B5 > B6 > B2 > B4. **B3 was selected for the final run.**

Notes on reading the table:
- Each configuration was run **once** (seed 42). Differences of about 1 point or less (B1 vs B5 vs B6) cannot be separated from run-to-run noise.
- Train loss is measured on augmented images with dropout active, so a train loss above the val loss (B4, B6) does not mean the model is underfitting in the usual sense. It reflects how hard the training task is made.
- Train–val loss gap (val minus train): B1 +0.18, B2 −0.06, **B3 +0.36**, B4 −0.13, B5 +0.17, B6 −0.32.

## 4. What each experiment tells us

- **Learning rate (B2, B1, B3):** val top-5 rose steadily with the learning rate: 81.1% at 1e-4, 87.5% at 3e-4 and 90.2% at 1e-3. At 8 epochs the lower rates had not finished learning, and the highest rate trained smoothly with no instability. B3 also had the largest train–val gap, so it fits the training data hardest, but it still generalized best. Because the trend was still rising at the top of the grid, the best rate may be above 1e-3 (not tested).
- **Freezing (B4, B5):** training only the head (B4) lost 19.6 points, so frozen ImageNet features alone are not enough. They still reach 67.9% top-5 against 4.5% for chance. Freezing just the early layers (B5) was a tie with full fine-tuning, which fits the idea that edges and textures are generic and the later layers hold the task-specific patterns.
- **Augmentation (B6):** strong augmentation did not help over 8 epochs. It made training harder (higher train loss) and narrowed the train–val gap, but val accuracy was the same as B1 within noise. It may need longer training to pay off (not tested).
- **Speed:** B4 was not faster than the full-fine-tuning runs, which suggests that decoding images on the 2 CPU cores, not the GPU, set the pace. B6 was about a third faster. The likely cause is that the basic pipeline includes `ColorJitter` (with a hue shift), which is CPU-expensive, and the strong pipeline does not (not verified by profiling).
- **Final run:** more data (75k vs 33k images), 224px input and 10 epochs raised val top-5 from 90.2% (B3) to 94.4%. These three changes were made together, so we cannot say how much each contributed. Epochs took about 765 s, so the run took about 2.1 hours on a T4.

## 5. Error analysis (final model, test set)

Full tables and figures are in [analysis.md](analysis.md) and `figures/`.

- **Most confused pairs are neighbours:** Lithuania ↔ Latvia (47 errors), Spain ↔ Portugal, Estonia ↔ Latvia, Indonesia ↔ Vietnam, Greece ↔ Turkey, India ↔ Nepal, Czechia ↔ Germany.
- **69% of all mistakes stay within the true continent.** Europe (95%), Africa (96%) and Asia (94%) are placed on the correct continent most reliably. South America (83%) and North America (88%) are the weakest.
- **Easiest countries** are visually distinctive territories (Cocos Islands, Macau, São Tomé, American Samoa, Åland, Christmas Island, Lebanon: F1 0.96–1.00). **Hardest** are large central and western European countries (France F1 0.33, Czechia, Italy, Slovakia, Spain, Hungary, Croatia, Belgium).
- **Small countries (BM, CC, MC, GI) scored well,** not poorly: recall 80–100%. Their test sets are tiny (16–36 images), so these numbers are noisy.

## 6. Predictions vs results

The predictions in [prediction.md](prediction.md) were committed before any run.

| Item | Predicted | Actual | Correct? |
|---|---|---|---|
| B1 val top-5 | ~75% | 87.5% | No (12.5 too low) |
| B2 vs B1 | worse, −3 to −5 | −6.4 | Direction yes |
| B3 vs B1 | worse, −3 | +2.7 | **No** |
| B4 vs B1 | worse, −8 | −19.6 | Direction yes, size far off |
| B5 vs B1 | better, +6 | −0.7 | **No** (a tie) |
| B6 vs B1 | worse, −11 | −0.8 | Direction yes, size far off |
| Train–val gap direction (B2…B6) | smaller / bigger / smaller / smaller / smaller | smaller / bigger / smaller / about the same / smaller | 4 of 5 |
| Confused pair Canada ↔ USA | confused | #14 of 1,178 pairs | Yes |
| Confused pairs Italy ↔ Monaco; Switzerland ↔ Austria | confused | almost none; Switzerland is not in the dataset | No |
| Hard: Poland | hard | recall 53% (rank 100 of 111) | Yes |
| Hard: Monaco, Liechtenstein | hard | recall 79% and 95% | No |
| Easy: Spain, Brazil | easy | recall 40% (rank 107) and 63% (rank 86) | No |
| Small countries much harder | harder | not harder | No |

The two main misjudgements: the learning rate was too low in the default configuration, and freezing the early layers did not give the gain expected from it.

## 7. Limitations

- **One seed per configuration.** Gaps of about 1 point are within noise, and the ranking of B1, B5 and B6 is not reliable.
- **Only 8 epochs in the sweep,** so slow-starting settings (lower learning rate, strong augmentation) were handicapped. A longer sweep could change the ranking.
- **Coarse learning-rate grid,** with the best value at its upper edge.
- **No pretrained-vs-random-init comparison** for EfficientNet. Every run started from ImageNet weights, so we show how much of the network to adapt, not how much transfer learning itself helped.
- **Configuration chosen on val.** The test set was kept clean, but the sweep winner is selected on val.
- **Final-run changes are confounded:** more data, 224px and 10 epochs changed together.
- **Small-country scores are noisy,** and they could be optimistic if images from the same road appear in both train and test. We did not check this.

## 8. Reproduce

Final run (Colab T4, about 2.1 hours, from the repo root):

```
python scripts/run_pipeline.py --model transfer --backbone efficientnet_b0 \
  --data-dir data/processed/streetview-256 --num-classes 111 \
  --crop-size 224 --resize-to 256 --epochs 10 --batch-size 128 --patience 4 --workers 2 --wandb \
  --lr 1e-3 --aug basic --freeze none --weight-decay 0.05 --dropout 0.3 --label-smoothing 0.1 \
  --no-use-hflip --eval-test --weights-dir <weights-dir> --run-name effb0_FINAL
```

Analysis:

```
python scripts/analyze_results.py --results docs/TT-efficient-net-b0/results/effb0_FINAL.json --out docs/TT-efficient-net-b0
```

## 9. Comparison with the other models (to add)

| Model | Params | Best sweep config | Val top-5 (sweep) | Final test top-1 | Final test top-5 | Test macro-F1 | Time per epoch |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (TT) | 4.15M | lr 1e-3, full fine-tune, basic aug | 90.2% | 77.6% | 94.2% | 0.779 | ~765 s (224px) |
| ResNet-18 (EH) | 11.2M | *to fill* | | | | | |
| MobileNetV3-Large (EW) | 4.3M | *to fill* | | | | | |

---

> **Teammates (EH, EW):** add your findings in your own section below. Edit **only your own
> section and your own row in the table in section 9**, and run `git pull` first so edits to
> this file don't conflict. Use the same layout as sections 1-7 above (headline result, sweep
> table B1-B6, what each experiment showed, limitations) so the three models are comparable.

## 10. ResNet-18 (EH)

*To fill in: headline val/test metrics, B1-B6 sweep table with W&B run names, takeaways, and the from-scratch GWTNet comparison if run.*

## 11. MobileNetV3-Large (EW)

*To fill in: headline val/test metrics, B1-B6 sweep table with W&B run names, takeaways.*

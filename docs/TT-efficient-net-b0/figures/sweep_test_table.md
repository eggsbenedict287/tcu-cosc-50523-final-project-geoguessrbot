| Question | Run | Change | Test top-1 | Test top-5 | Test macro-F1 |
|---|---|---|---|---|---|
| baseline | B1 | default (lr 3e-4) | 63.6% | 87.5% | 0.636 |
| learning rate | B2 | lr 1e-4 | 55.3% | 82.0% | 0.543 |
| learning rate | B3 | lr 1e-3 | 64.9% | 88.4% | 0.648 |
| learning rate | B8b | lr 3e-3 | 66.0% | 88.5% | 0.664 |
| learning rate | B8a | lr 2e-3 (winner) | 66.3% | 89.2% | 0.667 |
| freezing | B4 | head only (freeze all) | 42.3% | 69.2% | 0.406 |
| freezing | B5 | partial freeze | 62.3% | 86.9% | 0.623 |
| augmentation | B6 | strong augmentation | 64.6% | 88.1% | 0.643 |
| pretraining | B7 | from scratch (no ImageNet) | 31.5% | 60.1% | 0.284 |

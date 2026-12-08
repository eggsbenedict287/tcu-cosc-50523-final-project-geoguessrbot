# Country-Level Geolocation from Street-View Imagery with Transfer Learning (GeoGuessr Bot)

**Team GoodWillTuning** · TCU COSC 50523 Deep Learning, Final Project

## Description

Give the model one street-level photo and it predicts which country the photo was taken in, like the game [GeoGuessr](https://www.geoguessr.com/). People who play GeoGuessr pick up on regional cues such as road markings, vegetation and architecture. Learning those cues is hard for a model, which is what makes this a good deep learning problem. Outside the game, the same technique is useful for intelligence gathering, journalism and organizing travel photos.

The model chooses among **111 countries and territories**. We set out to answer two questions:

- **RQ1:** Which architecture performs best: ResNet-18, EfficientNet-B0 or MobileNetV3-Large?
- **RQ2:** Which single training change matters most: learning rate, strong data augmentation, freezing layers during transfer learning, or pretraining itself?

### Approach

| | |
|---|---|
| **Input** | One Google Street View image, resized once from 640×640 to 256×256, then to 160×160 (sweep) or 224×224 (final runs) during training |
| **Output** | A prediction over 111 countries and territories |
| **Baseline** | Logistic regression on raw pixels, France vs Japan |
| **Models** | ImageNet-pretrained ResNet-18, EfficientNet-B0 and MobileNetV3-Large, each with its classifier replaced by Dropout(0.3) → Linear(111) |
| **Training** | Cross-entropy loss, AdamW (weight decay 0.05), one-cycle learning-rate schedule, batch size 128, seed 42; the epoch with the lowest validation loss is kept |
| **Data splits** | 70 / 15 / 15 train / validation / test *within each country* (seed 42): 75,089 / 16,090 / 16,090 images |
| **Stage 1: sweep** | For each architecture, runs that each change **one** setting from a shared default (learning rate, freezing, augmentation, pretrained vs random weights), on 300 training images per country at 160×160 for 8 epochs |
| **Stage 2: final run** | The best sweep configuration (by validation top-5), retrained on more data, at 224×224 and for more epochs |

### Evaluation

- **Top-1, top-5 and top-10 accuracy**
- **Macro-F1**, so every country counts equally regardless of how many images it has
- **Confusion matrices** at the country and continent level, to find which countries the models mix up

## Results

Final models on the test set (16,090 images):

| Model | Epochs run (saved) | Top-1 | Top-5 | Top-10 | Macro-F1 |
|---|---|---|---|---|---|
| ResNet-18 | 80 (78) | 74.4% | 92.1% | 96.2% | 0.747 |
| EfficientNet-B0 | 13 (9) | 74.4% | **92.8%** | **96.9%** | 0.746 |
| MobileNetV3-Large | 8 (8) | 65.1% | 88.2% | 94.5% | 0.650 |

The logistic-regression baseline reached 73.0% test accuracy on its two-country task (chance is 50%).

**What mattered most (RQ2).** The ranking was the same for all three architectures, measured as the change in validation top-5 accuracy in the sweep:

1. Pretraining: training from random weights cost 22.6 to 27.7 points.
2. Fine-tuning the whole network: training only the new classifier cost 11.0 to 18.9 points.
3. Learning rate: 3.2 to 6.7 points between the best and worst rate tried.
4. Strong augmentation and partial freezing: about 2 points or less each.

**Errors.** Most mistakes are between neighboring countries (Lithuania–Latvia, Spain–Portugal, India–Nepal, Canada–United States). Large central and western European countries such as Czechia, Italy and France are the hardest, while small, visually distinctive territories are among the easiest.

More detail, including figures:
- EfficientNet-B0: [`docs/TT-efficient-net-b0/`](docs/TT-efficient-net-b0/) (results, analysis, architecture)
- ResNet-18: run results in [`results/resnet18/`](results/resnet18/), with an analysis of each run in `results/resnet18/analysis/`
- ResNet-18 architecture diagram: [`docs/figures/resnet18_torchview_simple.png`](docs/figures/resnet18_torchview_simple.png) (stage overview) and [`docs/figures/resnet18_torchview.svg`](docs/figures/resnet18_torchview.svg) (every layer)

### Dataset

[Streetview by Country](https://www.kaggle.com/datasets/sylshaw/streetview-by-country) (Kaggle): 107,269 Google Street View images (640×640) from 111 countries and territories, one folder per country. Most countries have about 1,000 images, but the smallest territories (Bermuda, the Cocos Islands, Monaco and Gibraltar) have only 110 to 237.

## Getting Started

The project can be run in **Google Colab**, so nothing needs to be installed locally. Environment setup is handled by [`notebooks/init.ipynb`](notebooks/init.ipynb), which clones this repo into the Colab runtime, configures git, and loads the dataset (caching it in your Google Drive). To run locally instead, install the dependencies with `pip install -r requirements.txt` (PyTorch with CUDA 12.8) (Setting up a Python Virtual Environment is recommended).

### Prerequisites (Running in Colab)

- A Google account (for Colab and Google Drive). The notebook mounts your Drive to cache the zipped dataset, so make sure you have enough free space for it (about `8GB`).
- A [Kaggle](https://www.kaggle.com/) account and API token. Your username and key are in the `kaggle.json` file you get from **Kaggle → Settings → API → Create New Token**.
- A GitHub account and a [Personal Access Token](https://github.com/settings/tokens) with write access to this repo, so you can push commits from Colab.
- A [Weights & Biases](https://wandb.ai/) account and API key, used to log the experiment runs.
- A GPU runtime is recommended (**Runtime → Change runtime type → GPU**)

### Setup

1. **Open the setup notebook in Colab.** Go to **File → Open notebook → GitHub**, paste this repo's URL, and open `notebooks/init.ipynb`.
2. **Enable a GPU.** Go to **Runtime → Change runtime type → Hardware accelerator: GPU**.
3. **Add your Colab Secrets.** Click the  **Secrets** icon in Colab's left sidebar, add each secret below with **+ Add new secret**, and turn on **Notebook access** for every one:

   | Secret | Value | Used for |
   |---|---|---|
   | `GITHUB_USERNAME` | Your GitHub username | `git config user.name` |
   | `GITHUB_EMAIL` | The email on your GitHub account | `git config user.email` |
   | `GITHUB_TOKEN` | Your GitHub Personal Access Token | Authenticating the `origin` remote so you can push |
   | `KAGGLE_USERNAME` | Your Kaggle username (`username` in `kaggle.json`) | Downloading the dataset |
   | `KAGGLE_KEY` | Your Kaggle API key (`key` in `kaggle.json`) | Downloading the dataset |
   | `WANDB_API_KEY` | Your Weights & Biases API key (from [wandb.ai/authorize](https://wandb.ai/authorize)) | Logging runs to W&B (`--wandb`) |

4. **Run the "Set up GitHub repository" cell.** It clones the repo into `/content/tcu-cosc-50523-final-project-geoguessrbot` (or runs `git pull` if it's already there) and sets up your git identity and credentials.
   > **Working on a branch other than `main`?** Check it out manually (`!git checkout <branch>`) before running the next cell.
5. **Run the dataset cell.** It mounts Google Drive (authorize access when prompted), then:
   - **First run:** downloads the dataset from Kaggle with `scripts/download_data.py` and saves a zip of it to `MyDrive/tcu-cosc-50523-final-project-geoguessrbot/streetview-by-country.zip`. This is slow, but you only have to do it once.
   - **Later runs:** copies the cached zip from Drive and unzips it into `data/raw/`.
6. **Resize the images once.** Decoding the full 640×640 images is slow, so the CNN runs read a 256×256 copy. This writes it to `data/streetview-256/`, the folder the CNN commands below read by default:
   ```
   !python scripts/preprocess_resize.py --dst data/streetview-256
   ```
   Add `--zip <path on Drive>` to also save a zip you can restore from in later sessions.

## Reproducing the Experiments

> **Running in Colab?** The commands below are already set up as cells in [`notebooks/init.ipynb`](notebooks/init.ipynb), in the order we ran them, so you can run the notebook top to bottom instead of typing them. This section lists them for running locally or changing a run.

Every experiment goes through [`scripts/run_pipeline.py`](scripts/run_pipeline.py), which builds the splits and runs the model chosen with `--model` (`baseline`, `resnet18`, `efficientnet_b0`, `mobilenet_v3_large` or `expr1_gwtnet`). Run `python scripts/run_pipeline.py --help` for every option. In Colab, put `!` before each command.

**Baseline (logistic regression, France vs Japan):**
```
python scripts/run_pipeline.py --list-countries          # country folder codes (FR, JP, ...)
python scripts/run_pipeline.py --countries FR JP --data-dir data/raw/streetview-by-country
```

**One sweep run** (the shared default configuration):
```
python scripts/run_pipeline.py --model mobilenet_v3_large --num-classes 111 \
    --image-size 160 --epochs 8 --lr 3e-4 --weight-decay 0.05 --batch-size 128 \
    --patience 99 --max-train-per-class 300 --run-name mnv3_B1_default
```
Change one flag from there to reproduce the other sweep runs, for example `--lr 1e-3`, `--freeze partial`, `--freeze all --lr 1e-3`, `--aug strong` or `--no-pretrained`.

**A whole sweep, back to back:**
```
python scripts/run_sweeps.py --model resnet18            # all runs, B1 to B10
python scripts/run_sweeps.py --model resnet18 --only B3 B8
python scripts/run_sweeps.py --dry-run                   # print the commands only
```
Finished runs are skipped and an interrupted run resumes from its last checkpoint, so it is safe to rerun. Runs are logged to Weights & Biases unless you pass `--no-wandb` (with `run_pipeline.py`, pass `--wandb` to turn logging on).

**Where results go:**
- `results/<model>/<run>.json`: config, per-epoch history and final validation/test metrics
- `results/<model>/experiment_log.csv`: one row per run
- `weights/<model>/<run>/`: checkpoints (git-ignored)

**Analysis and figures:**
```
python scripts/analyze_results.py --results results/resnet18/<run>.json --out results/resnet18/analysis/<run>
python scripts/plot_sweep_results.py      # sweep comparison chart
python scripts/plot_test_metrics.py       # test-set metric charts
python scripts/draw_resnet18.py --simple  # ResNet-18 diagram (needs Graphviz installed)
```
`analyze_results.py` writes training curves, top-k curves, country and continent confusion matrices, per-country F1 and an `analysis.md` summary.

## Project Structure

```
├── data/                       # Dataset goes here (gitignored; see scripts/download_data.py)
├── docs/
│   ├── TT-efficient-net-b0/    # EfficientNet-B0 write-up: results, analysis, architecture, figures
│   ├── figures/                # ResNet-18 architecture diagrams
│   └── ...                     # Proposal, midterm report and course guidelines
├── notebooks/
│   └── init.ipynb              # Colab setup: clone repo, git credentials, dataset download/cache
├── results/
│   └── <model>/                # Run JSONs, experiment_log.csv, logs/ and analysis/ per model
├── scripts/
│   ├── baseline/               # Logistic regression: model, trainer and pipeline
│   ├── resnet18/               # Pretrained ResNet-18 + 111-country head
│   ├── efficientnet_b0/        # Pretrained EfficientNet-B0 + head
│   ├── mobilenet_v3_large/     # Pretrained MobileNetV3-Large + head
│   ├── expr1_gwtnet/           # ResNet-18-style CNN trained from scratch (midterm experiment)
│   ├── common/
│   │   ├── cnn_pipeline.py     # Shared CNN training/evaluation, freeze modes, results JSON + log
│   │   ├── trainer.py          # Training and evaluation epoch loops
│   │   ├── metrics.py          # Top-k accuracy, precision/recall/F1
│   │   ├── transforms.py       # Basic (color jitter) and strong (TrivialAugment) augmentation
│   │   ├── dataset.py          # Dataset/DataLoader that streams images from disk
│   │   ├── preprocessing.py    # Dataset indexing, per-country splits, pixel statistics
│   │   ├── checkpoint.py       # Run names and checkpoint saving
│   │   └── seed.py             # Reproducibility helpers
│   ├── run_pipeline.py         # CLI entry point: builds splits and runs the selected model
│   ├── run_sweeps.py           # Runs a whole one-change-at-a-time sweep and analyzes each run
│   ├── analyze_results.py      # Figures and analysis.md for one finished run
│   ├── plot_sweep_results.py   # Sweep comparison chart
│   ├── plot_test_metrics.py    # Test-set metric charts
│   ├── draw_resnet18.py        # ResNet-18 diagram with torchview
│   ├── download_data.py        # Downloads the Kaggle dataset into data/raw/
│   └── preprocess_resize.py    # One-time 640px -> 256px resize, resumable, optional --zip for Drive
├── requirements.txt
└── README.md
```

## Authors

| Name | Email | Initial |
|---|---| --- |
| Tanner Temple | TANNER.TEMPLE@tcu.edu | TT |
| Esteban Hernandez-Anguiano | E.HERNANDEZ1798@tcu.edu | EH |
| Ethan Wong | E.W.WONG@tcu.edu | EW |

Davis College of Science & Engineering, Texas Christian University, Fort Worth, TX

## Sources

1. T. Weyand, I. Kostrikov, and J. Philbin, "PlaNet - Photo Geolocation with Convolutional Neural Networks," in *Proc. European Conference on Computer Vision (ECCV)*, 2016.
2. J. Hays and A. A. Efros, "IM2GPS: Estimating Geographic Information from a Single Image," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2008.
3. S. Shaw, "Streetview by Country," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/sylshaw/streetview-by-country

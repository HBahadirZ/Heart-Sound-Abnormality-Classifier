# Heart Sound Abnormality Classifier (HSAC)

**Binary classification of phonocardiogram (PCG) recordings:** **Normal** vs **Abnormal** (pathological murmurs). This repository is an end-to-end Python pipeline—from raw `.wav` preprocessing and time–frequency features, through classical ML and CNN baselines, to stratified **k-fold** evaluation with full metrics and plots.

> **Disclaimer:** Educational / research codebase only. Not a medical device and not intended for clinical decision-making without validation and oversight.

---

## Table of contents

- [What you get](#what-you-get)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Dataset](#dataset)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Full reproduction](#full-reproduction)
- [Evaluation & labels](#evaluation--labels)
- [Results](#results)
- [Tests](#tests)
- [References](#references)

---

## What you get

- **Preprocessing:** DC removal, Butterworth band-pass (25–400 Hz), amplitude normalization, manifest generation.
- **Features:** Log-mel spectrograms for CNN/sklearn (2D tensors) and **MFCC** features for classical models.
- **Models:** Random Forest, SVM (RBF), Logistic Regression (via [`evaluate.py`](evaluate.py)); 2D CNN on log-mel via [`scripts/train_cnn_kfold.py`](scripts/train_cnn_kfold.py).
- **Evaluation:** Stratified k-fold CV, pooled out-of-fold metrics, ROC/PR curves, confusion matrices, failure-case exports (written under [`outputs/eval/`](outputs/eval/)—regenerated locally, not committed).

---

## How it works

1. Place PhysioNet 2016 **training** WAVs under `data/training-*` (see [Dataset](#dataset)).
2. Run [`src/run.py`](src/run.py) to preprocess all recordings and write **log-mel** and **MFCC** tensors to `outputs/features/`.
3. Run sklearn baselines with [`evaluate.py`](evaluate.py), or the CNN with [`scripts/train_cnn_kfold.py`](scripts/train_cnn_kfold.py), or regenerate everything via [`scripts/run_full_pipeline.py`](scripts/run_full_pipeline.py).

Sampling rate is **2000 Hz**, single-channel PCG waveforms ([PhysioNet CinC 2016](https://archive.physionet.org/physiobank/database/challenge/2016/) training splits).

---

## Repository layout

```text
.
├── data/                    # YOU provide training-a … training-f (see .gitignore)
├── evaluate.py              # Metrics + k-fold for sklearn models; prediction .npz mode
├── results.md               # Written results summary & discussion
├── requirements.txt          # Pip dependencies (one package per line)
├── scripts/                 # One-shot pipeline, CNN k-fold, figures, LaTeX write-up helpers
├── src/
│   ├── run.py               # Entry: preprocessing + feature extraction
│   ├── loader.py           # Feature loading & stratified splits (seed-controlled)
│   ├── metrics.py
│   ├── common/constants.py
│   ├── data-loading/        # WAV I/O, filtering, manifest
│   ├── feature-extraction/  # Log-mel + MFCC
│   └── models/
│       ├── baseline/        # Classical models + training helpers
│       └── cnn/           # CNN definition
├── tests/                   # pytest
└── outputs/                 # Generated when you run the pipeline (gitignored)
```

---

## Dataset

- **Source:** [PhysioNet / Computing in Cardiology Challenge 2016 training data](https://archive.physionet.org/physiobank/database/challenge/2016/) (mirror / index linked there).
- **Layout:** Six folders **`training-a` … `training-f`**, each with `REFERENCE.csv` and `.wav` files, placed **directly** under **`data/`**:

```text
data/
  training-a/   REFERENCE.csv   *.wav
  training-b/
  ...
  training-f/
```

Download **`training.zip`** from the archive page and unzip it, or fetch each `training-*` folder. If the zip creates a subdirectory, move the six `training-*` folders so they sit directly under `data/` as above.

**Labels** in `REFERENCE.csv` encode **Normal**, **Abnormal**, and optionally **Unsure**. **Unsure** rows are excluded from supervised training/evaluation.

After preprocessing + feature extraction, there are **3,240** unique training recordings. The reported experiments used 3,541, because they also read the 301 copies in `data/validation` (see [`results.md`](results.md)). The code now skips that folder.

---

## Installation

Requires **Python 3.10+** recommended (3.9 may work depending on wheels for PyTorch).

```bash
git clone https://github.com/HBahadirZ/Heart-Sound-Abnormality-Classifier.git
cd Heart-Sound-Abnormality-Classifier
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**GPU:** PyTorch will use CUDA automatically when installed with a CUDA build and a compatible GPU is present. Classical models (`sklearn`) are CPU-focused; CNN training benefits from GPU.

---

## Quick start

**1 — Preprocess and extract features** (writes `data/manifest.csv` and `outputs/features/*.npy`):

```bash
python src/run.py
```

**2 — Baselines (example: 5-fold RF on MFCC):**

```bash
python evaluate.py --model rf --feature mfcc --kfold 5
```

Outputs land in a timestamped directory under `outputs/eval/` unless you pass `--outdir`.

**CNN** training is **not** wired into `evaluate.py` k-fold (`--model cnn` raises—use the script):

```bash
python scripts/train_cnn_kfold.py
```

---

## Full reproduction

After `outputs/features/` exists:

```bash
python scripts/run_full_pipeline.py
```

Or step-by-step:

```bash
python scripts/run_final_kfold_writeup.py   # RF/SVM × mel/MFCC; k-fold artifacts + write-up snippets
python scripts/train_cnn_kfold.py           # CNN k-fold checkpoints + metrics
python scripts/finalize_writeup.py            # Merge CNN stats into LaTeX/JSON summaries
python scripts/generate_proposal_figures.py   # Waveform / spectrogram figures → outputs/figures/
```

Typical artifact locations (after a full run):

- **CNN checkpoints:** `outputs/eval/kfold5_cnn_mel/cnn_fold*.pt`
- **Tables / summaries:** `outputs/eval/writeup/cv_baselines_table_full.tex`, `cv_baselines_summary_full.json`
- **Figures:** `outputs/figures/proposal_raw_vs_filtered.png`, `proposal_spectrograms.png`

SVM on flattened mel features can be slow on CPU; use `--kfold` sparingly when debugging.

---

## Evaluation & labels

- **Stored label convention** in tensors: **`1` = Abnormal**, **`−1` = Normal**, as in PhysioNet's own files (see [`src/common/constants.py`](src/common/constants.py)).
- Metrics treat **Abnormal (1) as the positive class**—so **recall/sensitivity** is “fraction of abnormal cases caught,” which aligns with screening-style priorities.
- **Primary protocol:** stratified **5-fold** cross-validation, **fixed random seed (42)** in [`src/loader.py`](src/loader.py), class balance preserved per fold.

For prediction-from-file evaluation:

```bash
python evaluate.py --preds path/to/predictions.npz
```

The `.npz` must contain **`y_true`**, **`y_pred`**, and optionally **`y_prob`** (probability of abnormal), all shape `(N,)`.

---

## Results

> **Status: provisional.** Two problems were found in the original run.
>
> 1. **The labels were swapped.** PhysioNet uses `1` = abnormal and `-1` = normal; the code had them the other way round. The numbers here are recalculated from the original predictions with the classes the right way round.
> 2. **301 recordings were counted twice.** The run also read `data/validation`, which PhysioNet describes as a copy of training recordings. The same recording could be in both the training and the test fold, so the scores may be too high.
>
> Both are fixed in the code. The models still have to be trained again on the 3,240 unique recordings to get final numbers.

Pooled **5-fold** metrics (per-fold tables and discussion in **[`results.md`](results.md)**):

| Model | Features | Accuracy | Sensitivity | Specificity | F1 | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | MFCC | 0.898 | 0.615 | 0.983 | 0.736 | 0.957 |
| CNN | Log-mel | 0.794 | 0.945 | 0.749 | 0.679 | 0.937 |

The Random Forest has the highest accuracy and AUC but misses 38% of abnormal recordings at its default threshold. The CNN misses under 6%, at the cost of more false alarms.

---

## Tests

```bash
pytest
```

[`pytest.ini`](pytest.ini) sets `pythonpath` so `data_loader` imports resolve. Tests use synthetic tiny datasets under `tmp_path`; integration-style tests marked for real PhysioNet data are optional.

---

## References

1. [PhysioNet 2016 Challenge paper (PDF)](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)
2. [Attention-based CNN survey example (Frontiers)](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1596150/full)
3. [Reference Colab-style implementation](https://github.com/18D070001/Heart_sound_classification)
4. [Spectrogram-based heart sound classification (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10294824/)
5. [Related CinC heart-sound repo](https://github.com/prasadm0re/Heart-Sound-Classification-CinC)

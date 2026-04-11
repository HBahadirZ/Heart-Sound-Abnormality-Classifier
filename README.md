# SFU CMPT 340 — PCG-Based Heart Sound Abnormality Classifier (HSAC)

This project develops an automated classifier to distinguish normal heart sounds from pathological murmurs using phonocardiogram (PCG) recordings, signal processing, and machine learning.

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/IQAf5ZyAdCZVR5Qvt-N6tot6Aaj4Z_sQsbVnc014Ll7MzPs) | [Slack channel](https://app.slack.com/client/T0A6GEB0UGP/C0A9M1X467N) | [Project report](https://www.overleaf.com/project/69a21e4f67f9d59317cd539f) |
| -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------------- |


## Table of Contents

1. [Main goal](#main-goal)
2. [Why we chose this project](#why-we-chose-this-project)
3. [Dataset](#dataset)
4. [Methods and techniques](#methods-and-techniques)
5. [Key references](#key-references)
6. [Results](#results)
7. [Limitations](#limitations)
8. [Demo](#demo)
9. [Installation](#installation)
10. [Reproducing this project](#repro)
11. [Guidance](#guide)

<a name="main-goal"></a>

## Main goal

Build a reliable binary classification pipeline that identifies whether heart sound recordings are **Normal** or **Abnormal**.

<a name="why-we-chose-this-project"></a>

## Why we chose this project

- **Medical impact:** Heart disease remains a major global health concern, and earlier detection can improve outcomes.
- **Clinical utility:** Computer-aided diagnostics can support physicians in screening and decision making.
- **Applied learning:** The project connects CMPT 340 signal processing concepts to a practical end-to-end system.

<a name="dataset"></a>

## Dataset

- **Primary dataset:** [PhysioNet/CinC Challenge 2016 training sets (PhysioBank archive)](https://archive.physionet.org/physiobank/database/challenge/2016/)
- **Number of samples:** PhysioNet 2016 training data; after preprocessing and manifesting we run 5-fold CV on **N = 3,541** recordings (see [`results.md`](results.md)).
- **Classes/annotations:** `Normal`, `Abnormal`, and `Unsure` for ambiguous cases.
- **Dimensionality:** 1D single-channel time-series data.
- **Modality and format:** PCG (heart sound) recordings stored as `.wav` audio.
- **Sampling rate:** 2000 Hz.
- **What is measured:** Heart sounds from chest auscultation at mitral, tricuspid, aortic, and pulmonic positions.

<a name="methods-and-techniques"></a>

## Methods and techniques

- **Signal preprocessing:** Butterworth band-pass filtering and amplitude normalization.
- **Feature extraction:** Spectrograms and Mel-Frequency Cepstral Coefficients (MFCCs).
- **Modeling:** 2D CNNs trained on time-frequency representations.
- **Baselines:** SVM and Random Forest for comparison against CNN performance.

<a name="key-references"></a>

## Key references

1. [PhysioNet 2016 Challenge Paper](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)
2. [Attention-Based CNNs for Heart Sound Classification](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1596150/full)
3. [Reference Implementation (Colab/PhysioNet 2016)](https://github.com/18D070001/Heart_sound_classification)
4. [Spectrogram-Based Heart Sound Signal Classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC10294824/)
5. [CinC Heart Sound Classification Repository](https://github.com/prasadm0re/Heart-Sound-Classification-CinC)

<a name="results"></a>

## Results

Artifacts include per-model metrics, ROC/PR plots, confusion matrices, failure-case CSVs, LaTeX snippets under `outputs/eval/writeup/`, and checkpoints under `outputs/eval/kfold5_cnn_mel/`. Full tables, per-fold stability, confusion matrices, and discussion are in **[`results.md`](results.md)**.

**Headline (stratified 5-fold CV, pooled out-of-fold metrics):** best overall configuration is **Random Forest + MFCC** (accuracy **0.898**, F1 **0.937**, AUC-ROC **0.957**). **CNN + log-mel** reaches accuracy **0.794**, F1 **0.848**, AUC-ROC **0.937**, with higher specificity and lower recall than RF+MFCC—see `results.md` for the trade-off summary.

<a name="limitations"></a>

## Limitations

- **Data variability:** Recording quality and acquisition equipment differ across samples.
- **Environmental noise:** Hospital and ambient sounds can reduce preprocessing effectiveness.
- **Safety scope:** This is a decision-support tool, not a replacement for a cardiologist.
- **Generalization risk:** Performance may not transfer to unseen institutions/devices without adaptation.

<a name="demo"></a>


### What to find where

```text
repository
├── data/
│   ├── training-a/ … training-f/   # raw PhysioNet splits (NOT committed)
│   └── manifest.csv                  # generated index of recordings
├── evaluate.py                       # evaluation harness (predictions or k-fold)
├── scripts/
│   ├── run_full_pipeline.py          # baselines + CNN + writeup + figures
│   ├── run_final_kfold_writeup.py
│   ├── train_cnn_kfold.py
│   ├── finalize_writeup.py
│   └── generate_proposal_figures.py
├── src/
│   ├── run.py                        # preprocessing + feature extraction
│   ├── loader.py                     # feature loading / splits
│   ├── metrics.py
│   ├── common/constants.py
│   ├── data-loading/data_loader.py
│   ├── feature-extraction/feature_extraction.py
│   └── models/
│       ├── baseline/                 # RF / SVM baselines + training helpers
│       ├── cnn/heart_cnn.py
│       └── data/loader.py
├── outputs/                          # generated (often gitignored); see Reproduction
│   ├── features/                     # .npy feature tensors
│   ├── eval/                         # k-fold metrics, plots, checkpoints
│   └── figures/
├── tests/                            # pytest
├── results.md
├── README.md
└── requirements.yml
```

<a name="installation"></a>

## 1. Installation

```bash
git clone https://github.com/sfu-cmpt340/2026_1_project_18.git
cd 2026_1_project_18
pip install -r requirements.yml
```

<a name="repro"></a>

## 2. Reproduction

### Getting the data

1. Open the **PhysioBank archive index** for the 2016 challenge training data: [PhysioNet 2016 challenge (archive)](https://archive.physionet.org/physiobank/database/challenge/2016/).
2. Either:
   - Download **`training.zip`** (full training archive listed on that page) and unzip it, **or**
   - Download the contents of each of **`training-a/` … `training-f/`** from the same index (folders are linked on that page).
3. Place the six split folders directly under `data/` so the layout looks like:

```
data/
  training-a/   REFERENCE.csv   a0001.wav …
  training-b/   REFERENCE.csv   b0001.wav …
  training-c/   REFERENCE.csv   c0001.wav …
  training-d/   REFERENCE.csv   d0001.wav …
  training-e/   REFERENCE.csv   e00001.wav …
  training-f/   REFERENCE.csv   f0001.wav …
```

If `training.zip` unpacks into a single subdirectory, move the `training-*` folders so they sit **directly** under `data/` as above.


### Running the pipeline

```bash
python src/run.py
```

This runs two stages:

- **Stage 1** – preprocesses every `.wav` (DC removal, 25–400 Hz band-pass filter, normalisation), caches signals as `.npy` files, and writes `data/manifest.csv`
- **Stage 2** – extracts log-mel spectrograms `(N, 1, 128, 313)` and MFCCs `(N, 40, 313)` and saves them to `outputs/features/`

Output will be saved in `outputs/`.

### Final results (proposal-aligned)

After `outputs/features/` exists, you can reproduce **baselines, CNN, metrics plots, Overleaf snippets, and proposal figures** in one shot:

```bash
python scripts/run_full_pipeline.py
```

Or step by step:

```bash
python scripts/run_final_kfold_writeup.py    # RF/SVM × mel/MFCC, 5-fold; writes outputs/eval/kfold5_* and outputs/eval/writeup/
python scripts/train_cnn_kfold.py            # CNN 5-fold on log-mel; checkpoints in outputs/eval/kfold5_cnn_mel/
python scripts/finalize_writeup.py           # Merges CNN row → cv_baselines_table_full.tex + paragraph_full
python scripts/generate_proposal_figures.py # Raw vs filtered waveforms + spectrograms → outputs/figures/
```

**Trained models:** fold checkpoints `outputs/eval/kfold5_cnn_mel/cnn_fold*.pt`. **Numbers for the report:** `outputs/eval/writeup/cv_baselines_table_full.tex` (or `cv_baselines_summary_full.json`). **Qualitative figures:** `outputs/figures/proposal_raw_vs_filtered.png`, `proposal_spectrograms.png`.

Use GPU if available (PyTorch picks CUDA automatically for the CNN step). SVM on full mel features can be slow on CPU; reduce `--k` only for debugging.

<a name="guide"></a>

## 3. Guidance

- Use [git](https://git-scm.com/book/en/v2)
  - Do NOT use history re-editing (rebase)
  - Commit messages should be informative:
    - No: 'this should fix it', 'bump' commit messages
    - Yes: 'Resolve invalid API call in updating X'
  - Do NOT include IDE folders (.idea), or hidden files. Update your .gitignore where needed.
  - Do NOT use the repository to upload data
- Use [VSCode](https://code.visualstudio.com/) or a similarly powerful IDE
- Use [Copilot for free](https://dev.to/twizelissa/how-to-enable-github-copilot-for-free-as-student-4kal)
- Sign up for [GitHub Education](https://education.github.com/)

# SFU CMPT 340 — PCG-Based Heart Sound Abnormality Classifier (HSAC)

This project develops an automated classifier to distinguish normal heart sounds from pathological murmurs using phonocardiogram (PCG) recordings, signal processing, and machine learning.

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/IQAf5ZyAdCZVR5Qvt-N6tot6Aaj4Z_sQsbVnc014Ll7MzPs) | [Slack channel](https://app.slack.com/client/T0A6GEB0UGP/C0A9M1X467N) | [Project report](https://www.overleaf.com/project/69a21e4f67f9d59317cd539f) |
| -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------------- |

- Timesheet: Link your timesheet (pinned in your project's Slack channel) where you track per student the time and tasks completed/participated for this project/
- Slack channel: Link your private Slack project channel.
- Project report: Link your Overleaf project report document.

## Video/demo/GIF

Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.

## Table of Contents

1. [Main goal](#main-goal)
2. [Why we chose this project](#why-we-chose-this-project)
3. [Dataset](#dataset)
4. [Methods and techniques](#methods-and-techniques)
5. [Key references](#key-references)
6. [Anticipated results](#anticipated-results)
7. [Demo](#demo)
8. [Installation](#installation)
9. [Reproducing this project](#repro)
10. [Guidance](#guide)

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
- **Number of samples:** ~3,126 recordings in the released training set, plus private held-out test recordings.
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

<a name="anticipated-results"></a>

## Anticipated results

### Planned artifacts

- Trained classifier for **Normal** vs **Abnormal** PCG recordings.
- Performance report with confusion matrix, accuracy, F1-score, sensitivity, specificity, and AUC-ROC.
- Visual comparisons of raw vs filtered waveforms.
- Diagnostic spectrograms highlighting characteristic pathological patterns.

### Mock quantitative results (illustrative)

| Metric | Target behavior | Example value |
| :--- | :--- | :--- |
| Model accuracy | High overall correctness | 94.5% |
| Sensitivity (recall) | Capture pathological cases | 92.0% |
| Specificity | Correctly identify healthy subjects | 96.0% |
| F1-score | Balance precision and recall | 0.93 |
| AUC-ROC | High discriminative power | 0.97 |

### Example confusion matrix (illustrative)

| | Predicted: Normal | Predicted: Abnormal |
| :--- | :--- | :--- |
| Actual: Normal | 480 (True Negative) | 20 (False Positive) |
| Actual: Abnormal | 35 (False Negative) | 465 (True Positive) |

## Limitations

- **Data variability:** Recording quality and acquisition equipment differ across samples.
- **Environmental noise:** Hospital and ambient sounds can reduce preprocessing effectiveness.
- **Safety scope:** This is a decision-support tool, not a replacement for a cardiologist.
- **Generalization risk:** Performance may not transfer to unseen institutions/devices without adaptation.

<a name="demo"></a>

## 1. Example demo

Run the full preprocessing and feature-extraction pipeline (see [Reproduction](#repro)). Outputs land under `outputs/`.

### What to find where

```bash
repository
├── data/
│   ├── training-a/              ## raw PhysioNet split (NOT committed)
│   ├── training-b/ … f/
│   └── manifest.csv             ## generated index of all recordings
├── src/
│   ├── run.py                   ## pipeline entry point
│   ├── common/
│   │   └── constants.py         ## all shared config values
│   ├── data-loading/
│   │   └── data_loader.py       ## loading, preprocessing, manifest building
│   └── feature-extraction/
│       └── feature_extraction.py ## mel-spectrogram + MFCC extraction
├── outputs/
│   ├── processed/               ## preprocessed .npy signal arrays (NOT committed)
│   └── features/                ## spectrograms.npy, mfccs.npy, labels.npy
├── README.md
└── requirements.yml
```

<a name="installation"></a>

## 2. Installation

```bash
git clone $THISREPO
cd $THISREPO
pip install -r requirements.yml
```

<a name="repro"></a>

## 3. Reproduction

### Getting the data

1. Open the **PhysioBank archive index** for the 2016 challenge training data:
   [https://archive.physionet.org/physiobank/database/challenge/2016/](https://archive.physionet.org/physiobank/database/challenge/2016/)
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

> **Do not commit the raw data.** It is already excluded by `.gitignore`.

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

## 4. Guidance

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

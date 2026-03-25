# SFU CMPT 340 Heart Sound Abnormality Classifier - HSAC

This repository is a template for your CMPT 340 course project.
Replace the title with your project title, and **add a snappy acronym that people remember (mnemonic)**.

Add a 1-2 line summary of your project here.

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/IQAf5ZyAdCZVR5Qvt-N6tot6Aaj4Z_sQsbVnc014Ll7MzPs) | [Slack channel](https://app.slack.com/client/T0A6GEB0UGP/C0A9M1X467N) | [Project report](https://www.overleaf.com/project/69a21e4f67f9d59317cd539f) |
| -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------------- |

- Timesheet: Link your timesheet (pinned in your project's Slack channel) where you track per student the time and tasks completed/participated for this project/
- Slack channel: Link your private Slack project channel.
- Project report: Link your Overleaf project report document.

## Video/demo/GIF

Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.

## Table of Contents

1. [Demo](#demo)

2. [Installation](#installation)

3. [Reproducing this project](#repro)

4. [Guidance](#guide)

<a name="demo"></a>

## 1. Example demo

A minimal example to showcase your work

```python
from amazing import amazingexample
imgs = amazingexample.demo()
for img in imgs:
    view(img)
```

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

1. Download the PhysioNet/CinC 2016 training sets from:
   https://physionet.org/content/challenge-2016/1.0.0/
2. Extract and place the folders directly under `data/` so the layout looks like:

```
data/
  training-a/   REFERENCE.csv   a0001.wav …
  training-b/   REFERENCE.csv   b0001.wav …
  training-c/   REFERENCE.csv   c0001.wav …
  training-d/   REFERENCE.csv   d0001.wav …
  training-e/   REFERENCE.csv   e00001.wav …
  training-f/   REFERENCE.csv   f0001.wav …
```

> **Do not commit the raw data.** It is already excluded by `.gitignore`.

### Running the pipeline

```bash
python src/run.py
```

This runs two stages:
- **Stage 1** – preprocesses every `.wav` (DC removal, 25–400 Hz band-pass filter, normalisation), caches signals as `.npy` files, and writes `data/manifest.csv`
- **Stage 2** – extracts log-mel spectrograms `(N, 1, 128, 313)` and MFCCs `(N, 40, 313)` and saves them to `outputs/features/`

Output will be saved in `outputs/`.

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

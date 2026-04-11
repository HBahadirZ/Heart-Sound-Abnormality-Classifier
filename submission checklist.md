# Submission Checklist — PCG-Based Heart Sound Abnormality Classifier

Use this checklist to verify all deliverables are complete before the final CMPT 340 project submission.

---

## Repository Structure

- [x] `README.md` — project description, installation, reproduction instructions
- [x] `requirements.yml` — all Python dependencies listed
- [x] `.gitignore` — excludes raw data (`data/training-*`), generated outputs (`outputs/`), and IDE files
- [x] `Project Proposal` — original proposal document in the repository root

## Source Code

- [x] `src/run.py` — main pipeline entry point (preprocessing + feature extraction)
- [x] `src/common/constants.py` — shared configuration values
- [x] `src/data-loading/data_loader.py` — WAV loading, Butterworth filtering, normalization, manifest generation
- [x] `src/feature-extraction/feature_extraction.py` — log-mel spectrogram and MFCC extraction
- [x] `src/loader.py` — feature loading and stratified split utilities
- [x] `src/metrics.py` — metrics computation and report generation
- [x] `src/models/cnn/heart_cnn.py` — CNN model definition
- [x] `src/models/baseline/baseline.py` — baseline model definitions
- [x] `evaluate.py` — evaluation harness (Mode A: from predictions, Mode B: k-fold CV)

## Scripts

- [x] `scripts/run_full_pipeline.py` — one-shot script to reproduce all baselines, CNN, and writeup
- [x] `scripts/run_final_kfold_writeup.py` — RF/SVM baselines with 5-fold CV
- [x] `scripts/train_cnn_kfold.py` — CNN 5-fold training with checkpoints
- [x] `scripts/finalize_writeup.py` — merges CNN row into LaTeX table and paragraph
- [x] `scripts/generate_proposal_figures.py` — generates signal processing figures

## Results and Evaluation Outputs

### Aggregate Metrics (per model configuration)

- [x] `outputs/eval/kfold5_cnn_mel/aggregate_metrics.json`
- [x] `outputs/eval/kfold5_rf_mel/aggregate_metrics.json`
- [x] `outputs/eval/kfold5_rf_mfcc/aggregate_metrics.json`
- [x] `outputs/eval/kfold5_svm_mel/aggregate_metrics.json`
- [x] `outputs/eval/kfold5_svm_mfcc/aggregate_metrics.json`

### Per-Fold Metrics

- [x] `outputs/eval/kfold5_cnn_mel/fold_metrics.json`
- [x] `outputs/eval/kfold5_rf_mel/fold_metrics.json`
- [x] `outputs/eval/kfold5_rf_mfcc/fold_metrics.json`
- [x] `outputs/eval/kfold5_svm_mel/fold_metrics.json`
- [x] `outputs/eval/kfold5_svm_mfcc/fold_metrics.json`

### Plots (per model configuration)

- [x] Confusion matrices (`confusion_matrix.png` in each `kfold5_*/` directory)
- [x] ROC curves (`roc_curve.png` in each `kfold5_*/` directory)
- [x] Precision-Recall curves (`pr_curve.png` in each `kfold5_*/` directory)

### Failure Analysis

- [x] `outputs/eval/kfold5_cnn_mel/failure_cases.csv`
- [x] `outputs/eval/kfold5_rf_mel/failure_cases.csv`
- [x] `outputs/eval/kfold5_svm_mel/failure_cases.csv`
- [x] `outputs/eval/writeup/failure_cases_discussion.md`

### Trained Model Checkpoints

- [x] `outputs/eval/kfold5_cnn_mel/cnn_fold1_best.pt` through `cnn_fold5_best.pt`

### Writeup Artifacts (LaTeX-ready)

- [x] `outputs/eval/writeup/cv_baselines_table_full.tex` — results table for Overleaf
- [x] `outputs/eval/writeup/cv_baselines_paragraph_full.tex` — discussion paragraph for Overleaf
- [x] `outputs/eval/writeup/cv_baselines_summary_full.json` — machine-readable summary

## Signal Processing Figures

- [x] `outputs/figures/proposal_raw_vs_filtered.png` — raw vs. band-pass filtered waveform
- [x] `outputs/figures/proposal_spectrograms.png` — log-mel spectrogram visualizations

## Extracted Features

- [x] `outputs/features/spectrograms.npy` — log-mel spectrograms (N, 1, 128, 313)
- [x] `outputs/features/mfccs.npy` — MFCCs (N, 40, 313)
- [x] `outputs/features/labels.npy` — ground-truth labels
- [x] `outputs/features/record_ids.npy` — recording identifiers

## Documentation

- [x] `results.md` — comprehensive results summary with tables and analysis
- [x] `submission checklist.md` — this file

---

## Proposal Deliverables Cross-Reference

The project proposal (Section 6) specified the following deliverables. Status of each:

| Proposed Deliverable | Status | Location |
| :--- | :---: | :--- |
| Trained classifier (Normal vs Abnormal) | Done | `outputs/eval/kfold5_cnn_mel/cnn_fold*.pt` + sklearn models |
| Confusion matrix | Done | `outputs/eval/kfold5_*/confusion_matrix.png` |
| Accuracy, F1-Score metrics | Done | `outputs/eval/kfold5_*/aggregate_metrics.json` |
| AUC-ROC curves | Done | `outputs/eval/kfold5_*/roc_curve.png` |
| Raw vs filtered waveform visualization | Done | `outputs/figures/proposal_raw_vs_filtered.png` |
| Diagnostic spectrograms | Done | `outputs/figures/proposal_spectrograms.png` |
| SVM/RF baselines for comparison | Done | `outputs/eval/kfold5_rf_*` and `outputs/eval/kfold5_svm_*` |

---

## Pre-Submission Final Checks

- [ ] All code runs without errors from a clean clone (`pip install -r requirements.yml` then `python src/run.py`)
- [ ] `outputs/` can be regenerated via `python scripts/run_full_pipeline.py`
- [ ] No raw data files committed (`.gitignore` covers `data/training-*`)
- [ ] No IDE or OS hidden files committed (`.idea/`, `.DS_Store`, etc.)
- [ ] Overleaf report updated with final results from `cv_baselines_table_full.tex`
- [ ] Timesheet is up to date
- [ ] Video/demo recorded (1:40–2:00 minutes max)
- [ ] README video/demo section filled in

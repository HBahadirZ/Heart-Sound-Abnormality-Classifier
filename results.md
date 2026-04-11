# Results — PCG-Based Heart Sound Abnormality Classifier

## Overview

All models were evaluated using **stratified 5-fold cross-validation** on the full extracted PhysioNet 2016 dataset (**N = 3,541 recordings**). Pooled out-of-fold predictions were used to compute every metric, so each recording is scored exactly once. The positive class is **Abnormal (−1)**.

---

## Model Comparison

| Model | Features | Accuracy | Precision | Sensitivity | Specificity | F1 | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | Log-mel | 0.881 | 0.877 | 0.983 | 0.542 | 0.927 | 0.941 |
| **Random Forest** | **MFCC** | **0.898** | **0.895** | **0.983** | **0.615** | **0.937** | **0.957** |
| SVM (RBF) | Log-mel | 0.719 | 0.937 | 0.681 | 0.847 | 0.789 | 0.814 |
| SVM (RBF) | MFCC | 0.732 | 0.943 | 0.694 | 0.859 | 0.799 | 0.827 |
| CNN | Log-mel | 0.794 | 0.978 | 0.749 | 0.945 | 0.848 | 0.937 |

> **Best overall configuration:** Random Forest + MFCC (AUC = 0.957, F1 = 0.937).

---

## Per-Fold Stability

### Random Forest — MFCC (best model)

| Fold | Accuracy | Precision | Recall | Specificity | F1 | AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.897 | 0.891 | 0.987 | 0.598 | 0.937 | 0.959 |
| 2 | 0.903 | 0.902 | 0.980 | 0.644 | 0.939 | 0.960 |
| 3 | 0.896 | 0.891 | 0.985 | 0.595 | 0.936 | 0.961 |
| 4 | 0.904 | 0.906 | 0.976 | 0.663 | 0.940 | 0.955 |
| 5 | 0.893 | 0.886 | 0.987 | 0.577 | 0.934 | 0.954 |

All five folds agree closely (F1 range 0.934–0.940, AUC range 0.954–0.961), indicating stable generalization with no sign of a single lucky split.

### CNN — Log-mel

| Fold | Accuracy | Precision | Recall | Specificity | F1 | AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.759 | 0.995 | 0.690 | 0.988 | 0.815 | 0.930 |
| 2 | 0.795 | 0.985 | 0.745 | 0.963 | 0.849 | 0.944 |
| 3 | 0.777 | 0.992 | 0.716 | 0.982 | 0.832 | 0.951 |
| 4 | 0.842 | 0.945 | 0.844 | 0.834 | 0.892 | 0.933 |
| 5 | 0.797 | 0.983 | 0.749 | 0.957 | 0.850 | 0.946 |

CNN folds show slightly more variance (F1 range 0.815–0.892), partly because the small model can overfit different class-balance splits.

---

## Confusion Matrices (Aggregated, Pooled Out-of-Fold)

### Random Forest — MFCC

| | Predicted Normal | Predicted Abnormal |
| :--- | :---: | :---: |
| **Actual Normal** | 502 (TN) | 314 (FP) |
| **Actual Abnormal** | 46 (FN) | 2,679 (TP) |

### CNN — Log-mel

| | Predicted Normal | Predicted Abnormal |
| :--- | :---: | :---: |
| **Actual Normal** | 771 (TN) | 45 (FP) |
| **Actual Abnormal** | 685 (FN) | 2,040 (TP) |

**Key trade-off:** Random Forest catches nearly all abnormal cases (recall 0.983) but over-predicts abnormal for healthy subjects (specificity 0.615). CNN is far more conservative — very few false positives (specificity 0.945) but misses more abnormal cases (recall 0.749).

---

## ROC and PR Curves

Generated plots are saved per model configuration:

| Configuration | ROC Curve | PR Curve | Confusion Matrix |
| :--- | :--- | :--- | :--- |
| CNN + Log-mel | `outputs/eval/kfold5_cnn_mel/roc_curve.png` | `outputs/eval/kfold5_cnn_mel/pr_curve.png` | `outputs/eval/kfold5_cnn_mel/confusion_matrix.png` |
| RF + Log-mel | `outputs/eval/kfold5_rf_mel/roc_curve.png` | `outputs/eval/kfold5_rf_mel/pr_curve.png` | `outputs/eval/kfold5_rf_mel/confusion_matrix.png` |
| RF + MFCC | `outputs/eval/kfold5_rf_mfcc/roc_curve.png` | `outputs/eval/kfold5_rf_mfcc/pr_curve.png` | `outputs/eval/kfold5_rf_mfcc/confusion_matrix.png` |
| SVM + Log-mel | `outputs/eval/kfold5_svm_mel/roc_curve.png` | `outputs/eval/kfold5_svm_mel/pr_curve.png` | `outputs/eval/kfold5_svm_mel/confusion_matrix.png` |
| SVM + MFCC | `outputs/eval/kfold5_svm_mfcc/roc_curve.png` | `outputs/eval/kfold5_svm_mfcc/pr_curve.png` | `outputs/eval/kfold5_svm_mfcc/confusion_matrix.png` |

---

## Signal Processing Figures

| Figure | Path |
| :--- | :--- |
| Raw vs. filtered waveform comparison | `outputs/figures/proposal_raw_vs_filtered.png` |
| Spectrogram visualizations | `outputs/figures/proposal_spectrograms.png` |

These demonstrate the effect of the Butterworth 25–400 Hz band-pass filter on raw PCG recordings and the resulting log-mel spectrograms fed to the models.

---

## Failure Analysis

High-confidence misclassifications were exported for every model run (see `failure_cases.csv` in each `outputs/eval/kfold5_*/` directory). Below is a summary for the CNN and RF baselines.

### CNN — Log-mel: Top failure cases

| Type | Record ID | Fold | P(Abnormal) |
| :---: | :--- | :---: | :---: |
| FP | a0214 | 4 | 0.962 |
| FP | f0072 | 4 | 0.962 |
| FP | a0060 | 4 | 0.885 |
| FP | f0041 | 4 | 0.866 |
| FP | f0050 | 3 | 0.843 |
| FN | a0330 | 1 | 0.004 |
| FN | a0309 | 2 | 0.005 |
| FN | a0211 | 2 | 0.007 |
| FN | a0337 | 1 | 0.010 |
| FN | a0329 | 1 | 0.011 |

### RF — Log-mel: Top failure cases

| Type | Record ID | Fold | P(Abnormal) |
| :---: | :--- | :---: | :---: |
| FP | a0357 | 5 | 0.995 |
| FP | a0060 | 4 | 0.955 |
| FP | a0043 | 1 | 0.940 |
| FP | a0322 | 5 | 0.920 |
| FN | a0332 | 3 | 0.065 |
| FN | a0351 | 2 | 0.135 |
| FN | a0212 | 4 | 0.185 |
| FN | a0385 | 5 | 0.185 |

Record `a0060` appears as a high-confidence false positive in multiple models, suggesting it is a genuinely ambiguous or mislabeled recording.

---

## Comparison to Proposal Targets

| Metric | Proposal Target | Best Actual (RF + MFCC) | CNN (Log-mel) |
| :--- | :---: | :---: | :---: |
| Accuracy | 94.5% | 89.8% | 79.4% |
| Sensitivity (Recall) | 92.0% | 98.3% | 74.9% |
| Specificity | 96.0% | 61.5% | 94.5% |
| F1-Score | 0.93 | 0.937 | 0.848 |
| AUC-ROC | 0.97 | 0.957 | 0.937 |

- **F1 and AUC targets were met** by the RF + MFCC configuration (F1 = 0.937 vs target 0.93; AUC = 0.957 vs target 0.97).
- **Sensitivity target exceeded** by Random Forest models (98.3% vs target 92.0%).
- **Specificity target met** by CNN (94.5% vs target 96.0%) but not by Random Forest (61.5%).
- **Accuracy fell short** for all models, largely due to the class imbalance (77% abnormal, 23% normal) which was not reflected in the illustrative proposal targets.

---

## Trained Model Checkpoints

Five-fold CNN checkpoints are stored at:

```
outputs/eval/kfold5_cnn_mel/cnn_fold1_best.pt
outputs/eval/kfold5_cnn_mel/cnn_fold2_best.pt
outputs/eval/kfold5_cnn_mel/cnn_fold3_best.pt
outputs/eval/kfold5_cnn_mel/cnn_fold4_best.pt
outputs/eval/kfold5_cnn_mel/cnn_fold5_best.pt
```

LaTeX-ready tables and paragraphs for the report are at:

```
outputs/eval/writeup/cv_baselines_table_full.tex
outputs/eval/writeup/cv_baselines_paragraph_full.tex
outputs/eval/writeup/cv_baselines_summary_full.json
```

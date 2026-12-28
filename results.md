# Results — PCG-Based Heart Sound Abnormality Classifier

> **Status: provisional.** Two problems were found in the original run.
>
> 1. **The labels were swapped.** PhysioNet uses `1` = abnormal and `-1` = normal; the code had them the other way round. The numbers here are recalculated from the original predictions with the classes the right way round.
> 2. **301 recordings were counted twice.** The run also read `data/validation`, which PhysioNet describes as a copy of training recordings. The same recording could be in both the training and the test fold, so the scores may be too high.
>
> Both are fixed in the code. The models still have to be trained again on the 3,240 unique recordings to get final numbers.

## Overview

All models were evaluated with **stratified 5-fold cross-validation** on 3,541 files (816 abnormal, 2,725 normal, including the 301 copies). Metrics use the pooled out-of-fold predictions. The positive class is **Abnormal (1)**, so sensitivity is the share of abnormal recordings that were caught.

Where the original confusion matrix was not published, precision and F1 were recovered from the rounded scores and can be off by 0.002. Accuracy and AUC do not change when the classes are swapped.

---

## Model Comparison

| Model | Features | Accuracy | Precision | Sensitivity | Specificity | F1 | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | Log-mel | 0.881 | 0.905 | 0.542 | 0.983 | 0.678 | 0.941 |
| Random Forest | MFCC | 0.898 | 0.916 | 0.615 | 0.983 | 0.736 | 0.957 |
| SVM (RBF) | Log-mel | 0.719 | 0.443 | 0.847 | 0.681 | 0.582 | 0.814 |
| SVM (RBF) | MFCC | 0.732 | 0.457 | 0.859 | 0.694 | 0.596 | 0.827 |
| CNN | Log-mel | 0.794 | 0.530 | 0.945 | 0.749 | 0.679 | 0.937 |

Random Forest + MFCC has the highest accuracy, F1 and AUC. The CNN has the highest sensitivity, which matters more for screening.

---

## Per-Fold Stability

### Random Forest — MFCC

| Fold | Accuracy | Precision | Sensitivity | Specificity | F1 | AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.897 | 0.933 | 0.598 | 0.987 | 0.729 | 0.959 |
| 2 | 0.903 | 0.905 | 0.644 | 0.980 | 0.753 | 0.960 |
| 3 | 0.896 | 0.924 | 0.595 | 0.985 | 0.724 | 0.961 |
| 4 | 0.904 | 0.893 | 0.663 | 0.976 | 0.761 | 0.955 |
| 5 | 0.893 | 0.931 | 0.577 | 0.987 | 0.712 | 0.954 |

### CNN — Log-mel

| Fold | Accuracy | Precision | Sensitivity | Specificity | F1 | AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.759 | 0.489 | 0.988 | 0.690 | 0.654 | 0.930 |
| 2 | 0.795 | 0.531 | 0.963 | 0.745 | 0.685 | 0.944 |
| 3 | 0.777 | 0.509 | 0.982 | 0.716 | 0.670 | 0.951 |
| 4 | 0.842 | 0.615 | 0.834 | 0.844 | 0.708 | 0.933 |
| 5 | 0.797 | 0.533 | 0.957 | 0.749 | 0.685 | 0.946 |

The CNN varies more between folds: its sensitivity ranges from 0.834 to 0.988. Its checkpoint for each fold was also chosen by AUC on that same fold, which favours the CNN slightly.

---

## Confusion Matrices (Pooled Out-of-Fold)

### Random Forest — MFCC

| | Predicted Normal | Predicted Abnormal |
| :--- | :---: | :---: |
| **Actual Normal** | 2,679 (TN) | 46 (FP) |
| **Actual Abnormal** | 314 (FN) | 502 (TP) |

### CNN — Log-mel

| | Predicted Normal | Predicted Abnormal |
| :--- | :---: | :---: |
| **Actual Normal** | 2,040 (TN) | 685 (FP) |
| **Actual Abnormal** | 45 (FN) | 771 (TP) |

**Key trade-off:** the Random Forest raises few false alarms (specificity 0.983) but misses 314 of 816 abnormal recordings. The CNN misses only 45, but flags 685 normal recordings. The Random Forest's high AUC suggests that a lower decision threshold would catch more abnormal cases; this has not been tested.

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

Confident mistakes from the original run, with the classes corrected. Each run also exports its own `failure_cases.csv`.

### CNN — Log-mel

| Type | Record ID | Fold | P(Abnormal) |
| :---: | :--- | :---: | :---: |
| FP | a0330 | 1 | 0.996 |
| FP | a0309 | 2 | 0.995 |
| FP | a0211 | 2 | 0.993 |
| FP | a0337 | 1 | 0.990 |
| FP | a0329 | 1 | 0.989 |
| FN | a0214 | 4 | 0.038 |
| FN | f0072 | 4 | 0.038 |
| FN | a0060 | 4 | 0.115 |
| FN | f0041 | 4 | 0.134 |
| FN | f0050 | 3 | 0.157 |

### RF — Log-mel

| Type | Record ID | Fold | P(Abnormal) |
| :---: | :--- | :---: | :---: |
| FP | a0332 | 3 | 0.935 |
| FP | a0351 | 2 | 0.865 |
| FP | a0212 | 4 | 0.815 |
| FP | a0385 | 5 | 0.815 |
| FN | a0357 | 5 | 0.005 |
| FN | a0060 | 4 | 0.045 |
| FN | a0043 | 1 | 0.060 |
| FN | a0322 | 5 | 0.080 |

Record `a0060` is a confident false negative in both models, so it is worth listening to.

---

## Comparison to Proposal Targets

| Metric | Proposal Target | RF + MFCC | CNN (Log-mel) |
| :--- | :---: | :---: | :---: |
| Accuracy | 94.5% | 89.8% | 79.4% |
| Sensitivity (Recall) | 92.0% | 61.5% | **94.5%** |
| Specificity | 96.0% | **98.3%** | 74.9% |
| F1-Score | 0.93 | 0.736 | 0.679 |
| AUC-ROC | 0.97 | 0.957 | 0.937 |

Bold values meet the target. The CNN meets the sensitivity target and the Random Forest meets the specificity target. No model meets the accuracy, F1 or AUC target.

The classes are imbalanced (23% abnormal, 77% normal), so accuracy alone says little: always answering "normal" would already score 77%.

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

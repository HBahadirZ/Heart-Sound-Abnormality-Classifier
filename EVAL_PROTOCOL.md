# HSAC Evaluation Protocol
**Group 18 — CMPT 340 — Heart Sound Abnormality Classifier**

---

## 1. Label Convention

| Label | Meaning | Role in evaluation |
|-------|---------|-------------------|
| `-1`  | **Abnormal** (pathological murmur) | **Positive class** — the class we want to detect |
| `1`   | **Normal** (healthy heart sound) | Negative class |

Treating Abnormal as positive means **recall = sensitivity = ability to catch pathological cases**, which is clinically the most important direction (a missed abnormal heart sound is more dangerous than a false alarm).

---

## 2. Handling "Unsure" Labels

The full PhysioNet 2016 dataset can include an "unsure" category. Our current subset (409 recordings) has none, but if they appear:

- **Exclude from both training and evaluation.** Unsure samples have ambiguous ground truth and would corrupt both the learning signal and the metric calculations.
- **Optional semi-supervised use:** If we want to leverage them, we can include them *only* as unlabelled data in a pre-training or self-supervised step — never in the supervised train/val sets.

This keeps every team member's reported numbers on the exact same label set.

---

## 3. Data Splitting Strategy

### Primary: Stratified 5-Fold Cross-Validation

All **final reported numbers** in the project report should come from 5-fold stratified CV:

- The class ratio (~71% Normal / ~29% Abnormal) is preserved in every fold.
- **Fixed random seed = 42** (hardcoded in `loader.py`) so every team member gets identical splits.
- Report **mean ± std** across folds for each metric.

This avoids the variance problem of a single train/val split on a small (409-sample) dataset.

### Secondary: Single 80/20 Split (for development)

During model development, debugging, and hyperparameter tuning, a quick single split is fine:

- 80% train / 20% validation, stratified, same seed.
- Use `loader.stratified_split()` for this.
- **Do not report these numbers as final results** — they're for iteration speed only.

### No Separate Test Set

With only 409 samples and a 71/29 imbalance, holding out a separate test set would leave too few abnormal samples per split. K-fold gives us a full-dataset evaluation with no sample wasted.

---

## 4. Metrics Suite

Every experiment must report all of the following (computed by `metrics.py`):

| Metric | What it tells us |
|--------|-----------------|
| **Confusion Matrix** | Raw TP / TN / FP / FN counts |
| **Accuracy** | Overall correctness (can be misleading with imbalance) |
| **Precision** | Of predicted abnormals, how many truly are |
| **Recall / Sensitivity** | Of actual abnormals, how many we catch — **most clinically important** |
| **Specificity** | Of actual normals, how many we correctly clear |
| **F1 Score** | Harmonic mean of precision and recall |
| **AUC-ROC** | Threshold-independent discriminative power (requires probability output) |

Additionally, the following plots are auto-generated:

- Confusion matrix heatmap
- ROC curve with AUC annotation
- Precision–Recall curve with AP annotation

---

## 5. How to Run

### Quick smoke test (self-test with synthetic data)
```bash
python src/metrics.py
```

### Evaluate from saved predictions
```bash
python evaluate.py --preds outputs/predictions.npz
```
The `.npz` file must contain arrays `y_true`, `y_pred`, and optionally `y_prob`.

### Run k-fold CV with a baseline model
```bash
# Random Forest baseline on log-mel features
python evaluate.py --model rf --feature mel --kfold 5

# SVM baseline on MFCCs
python evaluate.py --model svm --feature mfcc --kfold 5

# Logistic Regression
python evaluate.py --model lr --feature mel --kfold 5
```

### CNN evaluation
Once `train_cnn.py` is ready, save predictions to `.npz` format during training, then evaluate with:
```bash
python evaluate.py --preds outputs/cnn_predictions.npz
```

---

## 6. File Organization

```
repository/
├── src/
│   ├── metrics.py            # All metric functions + plotting
│   ├── loader.py             # Data loading + standardized splits
│   ├── feature_extraction.py # Already done — produces .npy files
│   ├── cnn.py                # CNN model definition
│   ├── train_cnn.py          # CNN training loop
│   ├── baseline.py           # Baseline model definitions
│   └── train_baseline.py     # Baseline training
├── evaluate.py               # CLI evaluation harness
├── outputs/
│   ├── features/             # .npy files from feature_extraction.py
│   └── eval/                 # Per-run: metrics JSON + plots
└── EVAL_PROTOCOL.md          # This document
```

---

## 7. Checklist Before Reporting Results

- [ ] Used the **same random seed** (42) for splitting
- [ ] Used **stratified 5-fold CV** (not a single split)
- [ ] Excluded any unsure labels
- [ ] Reported **all 7 metrics** (accuracy, precision, recall, specificity, F1, AUC, confusion matrix)
- [ ] Saved the `.npz` predictions file so results can be reproduced
- [ ] Included mean ± std across folds
- [ ] Used `class_weight="balanced"` (or equivalent) if using sklearn baselines — our dataset is imbalanced

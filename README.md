# CMPT 340 Project: PCG-Based Heart Sound Abnormality Classifier

This project develops an automated classifier to distinguish normal heart sounds from pathological murmurs using phonocardiogram (PCG) recordings, signal processing, and machine learning.

## Main Goal

Build a reliable binary classification pipeline that identifies whether heart sound recordings are **Normal** or **Abnormal**.

## Why We Chose This Project

- **Medical impact:** Heart disease remains a major global health concern, and earlier detection can improve outcomes.
- **Clinical utility:** Computer-aided diagnostics can support physicians in screening and decision making.
- **Applied learning:** The project connects CMPT 340 signal processing concepts to a practical end-to-end system.

## Dataset

- **Primary dataset:** [PhysioNet/Computing in Cardiology Challenge 2016 (CinC)](https://archive.physionet.org/challenge/2016/)
- **Number of samples:** ~3,126 recordings in the released training set, plus private held-out test recordings.
- **Classes/annotations:** `Normal`, `Abnormal`, and `Unsure` for ambiguous cases.
- **Dimensionality:** 1D single-channel time-series data.
- **Modality and format:** PCG (heart sound) recordings stored as `.wav` audio.
- **Sampling rate:** 2000 Hz.
- **What is measured:** Heart sounds from chest auscultation at mitral, tricuspid, aortic, and pulmonic positions.

## Methods and Techniques

- **Signal preprocessing:** Butterworth band-pass filtering and amplitude normalization.
- **Feature extraction:** Spectrograms and Mel-Frequency Cepstral Coefficients (MFCCs).
- **Modeling:** 2D CNNs trained on time-frequency representations.
- **Baselines:** SVM and Random Forest for comparison against CNN performance.

## Key References

1. [PhysioNet 2016 Challenge Paper](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)
2. [Attention-Based CNNs for Heart Sound Classification](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1596150/full)
3. [Reference Implementation (Colab/PhysioNet 2016)](https://github.com/18D070001/Heart_sound_classification)
4. [Spectrogram-Based Heart Sound Signal Classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC10294824/)
5. [CinC Heart Sound Classification Repository](https://github.com/prasadm0re/Heart-Sound-Classification-CinC)

## Anticipated Results

### Planned Artifacts

- Trained classifier for **Normal** vs **Abnormal** PCG recordings.
- Performance report with confusion matrix, accuracy, F1-score, sensitivity, specificity, and AUC-ROC.
- Visual comparisons of raw vs filtered waveforms.
- Diagnostic spectrograms highlighting characteristic pathological patterns.

### Mock Quantitative Results (Illustrative)

| Metric | Target Behavior | Example Value |
| :--- | :--- | :--- |
| Model Accuracy | High overall correctness | 94.5% |
| Sensitivity (Recall) | Capture pathological cases | 92.0% |
| Specificity | Correctly identify healthy subjects | 96.0% |
| F1-Score | Balance precision and recall | 0.93 |
| AUC-ROC | High discriminative power | 0.97 |

### Example Confusion Matrix (Illustrative)

| | Predicted: Normal | Predicted: Abnormal |
| :--- | :--- | :--- |
| Actual: Normal | 480 (True Negative) | 20 (False Positive) |
| Actual: Abnormal | 35 (False Negative) | 465 (True Positive) |

## Limitations

- **Data variability:** Recording quality and acquisition equipment differ across samples.
- **Environmental noise:** Hospital and ambient sounds can reduce preprocessing effectiveness.
- **Safety scope:** This is a decision-support tool, not a replacement for a cardiologist.
- **Generalization risk:** Performance may not transfer to unseen institutions/devices without adaptation.


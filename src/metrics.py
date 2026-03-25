"""
metrics.py  –  Evaluation metrics for the Heart Sound Abnormality Classifier (HSAC)
===================================================================================
Provides helper functions that accept raw NumPy arrays (y_true, y_pred, y_prob)
and return every metric requested in the project proposal, plus publication-ready
plots (confusion matrix heatmap, ROC curve, precision-recall curve).

Label convention (PhysioNet 2016):
    -1  →  Abnormal  (positive class)
     1  →  Normal    (negative class)

All functions treat **Abnormal (-1) as the positive class** so that
recall  = sensitivity = ability to catch pathological cases,
which is the clinically important direction.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    classification_report,
)


# ---------------------------------------------------------------------------
# 1.  Scalar metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, y_prob=None):
    """Return a dict of all scalar evaluation metrics.

    Parameters
    ----------
    y_true : array-like of {-1, 1}
        Ground-truth labels.
    y_pred : array-like of {-1, 1}
        Hard predictions.
    y_prob : array-like of float, optional
        Predicted probability of the **positive class (Abnormal, -1)**.
        Required for AUC computation.

    Returns
    -------
    dict  –  keys: accuracy, precision, recall, specificity, f1, auc
             plus the raw confusion-matrix counts (TP, TN, FP, FN).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # sklearn treats the higher label as positive by default.
    # We want -1 (Abnormal) as positive, so set pos_label=-1.
    pos = -1

    cm = confusion_matrix(y_true, y_pred, labels=[1, -1])
    # cm layout with labels=[1, -1]:
    #               pred 1    pred -1
    #  true  1  [[  TN         FP  ],
    #  true -1   [  FN         TP  ]]
    tn, fp, fn, tp = cm.ravel()

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=pos, zero_division=0)
    rec  = recall_score(y_true, y_pred, pos_label=pos, zero_division=0)     # sensitivity
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0                         # specificity
    f1   = f1_score(y_true, y_pred, pos_label=pos, zero_division=0)

    results = {
        "accuracy":    round(acc,  4),
        "precision":   round(prec, 4),
        "recall":      round(rec,  4),   # = sensitivity
        "specificity": round(spec, 4),
        "f1":          round(f1,   4),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        # roc_auc_score expects P(positive).  Our positive is -1.
        auc = roc_auc_score((y_true == pos).astype(int), y_prob)
        results["auc"] = round(auc, 4)

    return results


def print_report(y_true, y_pred, y_prob=None):
    """Pretty-print all metrics to stdout."""
    m = compute_metrics(y_true, y_pred, y_prob)
    print("=" * 50)
    print("  HSAC Evaluation Report")
    print("=" * 50)
    print(f"  Accuracy      : {m['accuracy']:.4f}")
    print(f"  Precision     : {m['precision']:.4f}")
    print(f"  Recall (Sens) : {m['recall']:.4f}")
    print(f"  Specificity   : {m['specificity']:.4f}")
    print(f"  F1 Score      : {m['f1']:.4f}")
    if "auc" in m:
        print(f"  AUC-ROC       : {m['auc']:.4f}")
    print("-" * 50)
    print(f"  TP={m['TP']}  FP={m['FP']}  FN={m['FN']}  TN={m['TN']}")
    print("=" * 50)
    # Also print sklearn's classification_report for convenience
    target_names = ["Normal (1)", "Abnormal (-1)"]
    print("\n" + classification_report(y_true, y_pred, labels=[1, -1],
                                       target_names=target_names, zero_division=0))
    return m


# ---------------------------------------------------------------------------
# 2.  Plotting helpers
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot and optionally save a confusion-matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[1, -1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal (1)", "Abnormal (-1)"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal (1)", "Abnormal (-1)"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    # Annotate cells
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=18, fontweight="bold", color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[saved] {save_path}")
    plt.close(fig)
    return fig


def plot_roc_curve(y_true, y_prob, save_path=None):
    """Plot ROC curve with AUC annotation.

    Parameters
    ----------
    y_prob : array-like
        Predicted probability of Abnormal (-1).
    """
    y_bin = (np.asarray(y_true) == -1).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, y_prob)
    auc_val = roc_auc_score(y_bin, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[saved] {save_path}")
    plt.close(fig)
    return fig


def plot_precision_recall_curve(y_true, y_prob, save_path=None):
    """Plot Precision-Recall curve with AP annotation."""
    y_bin = (np.asarray(y_true) == -1).astype(int)
    prec_arr, rec_arr, _ = precision_recall_curve(y_bin, y_prob)
    ap = average_precision_score(y_bin, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec_arr, prec_arr, lw=2, label=f"AP = {ap:.3f}")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[saved] {save_path}")
    plt.close(fig)
    return fig


def generate_full_report(y_true, y_pred, y_prob=None, output_dir="outputs/eval"):
    """One-call convenience: print metrics + save all plots to *output_dir*."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    m = print_report(y_true, y_pred, y_prob)
    plot_confusion_matrix(y_true, y_pred,
                          save_path=f"{output_dir}/confusion_matrix.png")
    if y_prob is not None:
        plot_roc_curve(y_true, y_prob,
                       save_path=f"{output_dir}/roc_curve.png")
        plot_precision_recall_curve(y_true, y_prob,
                                   save_path=f"{output_dir}/pr_curve.png")
    return m


# ---------------------------------------------------------------------------
# 3.  Quick self-test  (run:  python metrics.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)
    # Simulate 200 samples with 30 % abnormal
    n = 200
    y_true = np.random.choice([1, -1], size=n, p=[0.7, 0.3])
    # Noisy predictions
    y_prob = np.where(y_true == -1,
                      np.random.beta(5, 2, size=n),
                      np.random.beta(2, 5, size=n))
    y_pred = np.where(y_prob >= 0.5, -1, 1)

    generate_full_report(y_true, y_pred, y_prob, output_dir="outputs/eval_selftest")

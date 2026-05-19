"""
evaluate.py  –  End-to-end evaluation harness for HSAC
======================================================
Takes a trained model (or a prediction file) and produces the full
metrics suite with plots.  Supports two modes:

  Mode A – From saved predictions
  --------------------------------
      python evaluate.py --preds outputs/predictions.npz

      The .npz file should contain:
          y_true  : (N,)  ground-truth labels {-1, 1}
          y_pred  : (N,)  hard predictions    {-1, 1}
          y_prob  : (N,)  P(Abnormal)         [0, 1]   (optional)

  Mode B – Run k-fold cross-validation with a model
  --------------------------------------------------
      python evaluate.py --model rf --feature mel --kfold 5

      Trains sklearn baselines inside each stratified fold. For CNN training and
      k-fold CNN metrics use: python scripts/train_cnn_kfold.py

All outputs land in  outputs/eval/<run_name>/
"""

import argparse, csv, json, os, time
import numpy as np

# ── project imports ──
from src.loader import load_features, stratified_kfold, stratified_split
from src.metrics import compute_metrics, print_report, generate_full_report


# ====================================================================
# Mode A: evaluate from a saved .npz of predictions
# ====================================================================
def evaluate_from_file(pred_path, output_dir):
    data = np.load(pred_path)
    y_true = data["y_true"]
    y_pred = data["y_pred"]
    y_prob = data.get("y_prob", None)

    print(f"\n  Evaluating predictions from: {pred_path}")
    print(f"  Samples: {len(y_true)}\n")
    m = generate_full_report(y_true, y_pred, y_prob, output_dir=output_dir)
    return m


# ====================================================================
# Mode B: k-fold cross-validation (trains the model inside each fold)
# ====================================================================
def evaluate_kfold(model_name, feature_type, k, output_dir, failure_top_k=5):
    """Run stratified k-fold CV end-to-end.

    To plug in your own model, add a branch in _get_model() below.
    """
    log_mels, mfccs, labels, record_ids = load_features(return_record_ids=True)
    X = log_mels if feature_type == "mel" else mfccs

    fold_metrics = []
    all_y_true, all_y_pred, all_y_prob = [], [], []
    all_fold_idx, all_record_ids = [], []

    for fold, (tr_idx, va_idx) in enumerate(stratified_kfold(labels, k=k)):
        print(f"\n{'='*40}  Fold {fold+1}/{k}  {'='*40}")
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = labels[tr_idx], labels[va_idx]

        model = _get_model(model_name)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_va)
        y_prob = model.predict_proba(X_va) if hasattr(model, "predict_proba") else None

        m = compute_metrics(y_va, y_pred, y_prob)
        m["fold"] = fold + 1
        fold_metrics.append(m)
        print(f"  Fold {fold+1}:  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}"
              + (f"  auc={m['auc']:.4f}" if "auc" in m else ""))

        all_y_true.extend(np.asarray(y_va).tolist())
        all_y_pred.extend(np.asarray(y_pred).tolist())
        if y_prob is not None:
            all_y_prob.extend(np.asarray(y_prob, dtype=float).ravel().tolist())
        all_fold_idx.extend([fold + 1] * len(va_idx))
        all_record_ids.extend(record_ids[va_idx].tolist())

    # ── aggregate ──
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob) if all_y_prob else None

    print(f"\n{'='*40}  Aggregated ({k}-Fold)  {'='*40}")
    m_agg = generate_full_report(all_y_true, all_y_pred, all_y_prob,
                                 output_dir=output_dir)

    # ── per-fold summary table ──
    _print_fold_table(fold_metrics)

    # ── save everything ──
    os.makedirs(output_dir, exist_ok=True)
    np.savez(f"{output_dir}/predictions.npz",
             y_true=all_y_true, y_pred=all_y_pred,
             **({"y_prob": all_y_prob} if all_y_prob is not None else {}))
    with open(f"{output_dir}/fold_metrics.json", "w") as f:
        json.dump(fold_metrics, f, indent=2)
    with open(f"{output_dir}/aggregate_metrics.json", "w") as f:
        json.dump(m_agg, f, indent=2)

    _write_failure_cases_csv(
        f"{output_dir}/failure_cases.csv",
        all_y_true,
        all_y_pred,
        all_y_prob,
        all_fold_idx,
        all_record_ids,
        top_k=failure_top_k,
    )

    return m_agg, fold_metrics


def _write_failure_cases_csv(path, y_true, y_pred, y_prob, fold_ids, record_ids, top_k=5):
    """Export high-confidence false positives and false negatives for discussion."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob) if y_prob is not None else None

    mistakes = []
    for i in range(len(y_true)):
        yt, yp = int(y_true[i]), int(y_pred[i])
        if yt == 1 and yp == -1:
            etype = "FP"
        elif yt == -1 and yp == 1:
            etype = "FN"
        else:
            continue
        p = float(y_prob[i]) if y_prob is not None else float("nan")
        mistakes.append({
            "error_type": etype,
            "record_id": str(record_ids[i]),
            "fold": fold_ids[i],
            "y_true": yt,
            "y_pred": yp,
            "prob_abnormal": round(p, 6),
        })

    fps = [r for r in mistakes if r["error_type"] == "FP"]
    fns = [r for r in mistakes if r["error_type"] == "FN"]
    fps.sort(key=lambda r: r["prob_abnormal"], reverse=True)
    fns.sort(key=lambda r: r["prob_abnormal"])
    selected = fps[:top_k] + fns[:top_k]

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "error_type", "record_id", "fold", "y_true", "y_pred", "prob_abnormal",
        ])
        w.writeheader()
        w.writerows(selected)
    print(f"[saved] {path}  ({len(selected)} rows: top {top_k} FP + top {top_k} FN)")


def _print_fold_table(fold_metrics):
    keys = ["accuracy", "precision", "recall", "specificity", "f1"]
    if "auc" in fold_metrics[0]:
        keys.append("auc")
    header = "Fold  " + "  ".join(f"{k:>10}" for k in keys)
    print("\n" + header)
    print("-" * len(header))
    vals = {k: [] for k in keys}
    for m in fold_metrics:
        row = f"  {m['fold']}   "
        for k in keys:
            row += f"  {m[k]:10.4f}"
            vals[k].append(m[k])
        print(row)
    # mean ± std
    row_mean = " Mean "
    row_std  = " Std  "
    for k in keys:
        row_mean += f"  {np.mean(vals[k]):10.4f}"
        row_std  += f"  {np.std(vals[k]):10.4f}"
    print("-" * len(header))
    print(row_mean)
    print(row_std)
    print()


# ====================================================================
# Model factory  –  add your models here
# ====================================================================
class _SklearnWrapper:
    """Thin wrapper so sklearn models work with our flattened features."""
    def __init__(self, clf):
        self.clf = clf

    def fit(self, X, y):
        self.clf.fit(X.reshape(len(X), -1), y)

    def predict(self, X):
        return self.clf.predict(X.reshape(len(X), -1))

    def predict_proba(self, X):
        proba = self.clf.predict_proba(X.reshape(len(X), -1))
        # Return P(Abnormal = -1).  Class order depends on clf.classes_.
        idx = list(self.clf.classes_).index(-1)
        return proba[:, idx]


def _get_model(name):
    """Return an untrained model object.  Add new models as elif branches."""
    if name == "svm":
        from sklearn.svm import SVC
        return _SklearnWrapper(SVC(kernel="rbf", probability=True,
                                   class_weight="balanced", random_state=42))
    elif name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return _SklearnWrapper(RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42))
    elif name == "lr":
        from sklearn.linear_model import LogisticRegression
        return _SklearnWrapper(LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42))
    elif name == "cnn":
        raise NotImplementedError(
            "Use scripts/train_cnn_kfold.py for stratified k-fold CNN training and metrics, "
            "or evaluate saved OOF predictions with: python evaluate.py --preds outputs/eval/kfold5_cnn_mel/predictions.npz"
        )
    else:
        raise ValueError(f"Unknown model: {name}")


# ====================================================================
# CLI
# ====================================================================
def main():
    ap = argparse.ArgumentParser(description="HSAC Evaluation Harness")
    ap.add_argument("--preds",   type=str, default=None,
                    help="Path to predictions .npz file (Mode A)")
    ap.add_argument("--model",   type=str, default="rf",
                    choices=["svm", "rf", "lr", "cnn"],
                    help="Model to evaluate via k-fold (Mode B)")
    ap.add_argument("--feature", type=str, default="mel",
                    choices=["mel", "mfcc"],
                    help="Feature type (Mode B)")
    ap.add_argument("--kfold",   type=int, default=5,
                    help="Number of CV folds (Mode B)")
    ap.add_argument("--failure-top-k", type=int, default=5,
                    dest="failure_top_k",
                    help="Top FP and top FN mistakes to list in failure_cases.csv (Mode B)")
    ap.add_argument("--outdir",  type=str, default=None,
                    help="Output directory (auto-generated if omitted)")
    args = ap.parse_args()

    tag = time.strftime("%Y%m%d_%H%M%S")
    if args.preds:
        out = args.outdir or f"outputs/eval/from_preds_{tag}"
        evaluate_from_file(args.preds, out)
    else:
        out = args.outdir or f"outputs/eval/{args.model}_{args.feature}_{args.kfold}fold_{tag}"
        evaluate_kfold(args.model, args.feature, args.kfold, out,
                       failure_top_k=args.failure_top_k)


if __name__ == "__main__":
    main()

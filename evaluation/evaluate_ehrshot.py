#!/usr/bin/env python3
"""
EHRSHOT Prediction Evaluation Script.

Evaluates the multi-agent pipeline predictions against gold labels.
Computes: AUROC, AUPRC, Accuracy, F1, Sensitivity, Specificity, Confusion Matrix.

Usage:
    python evaluate_ehrshot.py \
        --predictions results/runs/{run_name}/final/all_predictions.json \
        --output_dir results/runs/{run_name}/scores/
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, matthews_corrcoef,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modeling"))


def load_predictions(path: str) -> List[Dict]:
    """Load predictions JSON file."""
    with open(path) as f:
        return json.load(f)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
    """Compute all evaluation metrics.

    Args:
        y_true: Ground truth labels (0 or 1).
        y_pred: Binary predictions (0 or 1).
        y_score: Confidence scores (float 0-1, for AUROC/AUPRC).

    Returns:
        Dict of metric name -> value.
    """
    if len(y_true) == 0:
        return {"error": "No valid samples"}

    # Filter out None predictions
    valid = ~np.isnan(y_pred) & (y_pred != -1) & ~pd.isna(y_score)
    y_true_v = y_true[valid].astype(int)
    y_pred_v = y_pred[valid].astype(int)
    y_score_v = y_score[valid].astype(float)

    if len(y_true_v) == 0:
        return {"error": "No valid predictions after filtering None"}

    metrics = {}

    # --- Primary metrics (threshold-independent, suitable for imbalanced data) ---
    if len(np.unique(y_true_v)) < 2:
        metrics["auroc"] = 0.5
        metrics["auprc"] = 0.0
    else:
        metrics["auroc"] = float(roc_auc_score(y_true_v, y_score_v))
        metrics["auprc"] = float(average_precision_score(y_true_v, y_score_v))

    # --- Threshold-dependent metrics ---
    tn, fp, fn, tp = confusion_matrix(y_true_v, y_pred_v, labels=[0, 1]).ravel()
    metrics["confusion_matrix"] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    metrics["accuracy"] = float(accuracy_score(y_true_v, y_pred_v))
    metrics["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    metrics["ppv"] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    metrics["npv"] = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    # F1 only meaningful if the model actually predicts positives
    if tp > 0:
        metrics["f1"] = float(f1_score(y_true_v, y_pred_v, zero_division=0))
    else:
        metrics["f1"] = None  # model never predicted positive — F1 undefined
    metrics["mcc"] = float(matthews_corrcoef(y_true_v, y_pred_v))

    # Prevalence
    metrics["prevalence"] = float(y_true_v.mean())
    metrics["prediction_rate"] = float(y_pred_v.mean())
    metrics["num_samples"] = len(y_true_v)
    metrics["num_positive"] = int(y_true_v.sum())
    metrics["num_negative"] = int((1 - y_true_v).sum())

    # Classification report as string (handle single-class edge case)
    try:
        metrics["classification_report"] = classification_report(
            y_true_v, y_pred_v, target_names=["No", "Yes"], zero_division=0,
            labels=[0, 1],
        )
    except ValueError:
        metrics["classification_report"] = "(all samples belong to a single class)"

    return metrics


def bootstrap_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray,
                      n_bootstrap: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Compute bootstrap mean ± std for accuracy and F1.

    Returns dict with acc_mean, acc_std, f1_mean, f1_std.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = []
    f1s = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        yt = y_true[idx].astype(int)
        yp = y_pred[idx].astype(int)
        if len(np.unique(yt)) < 2 or len(np.unique(yp)) < 2:
            # Degenerate bootstrap sample — skip for F1, but acc is still valid
            if len(yt) > 0:
                accs.append(float(accuracy_score(yt, yp)))
        else:
            accs.append(float(accuracy_score(yt, yp)))
            f1s.append(float(f1_score(yt, yp, zero_division=0)))

    result = {
        "acc_mean": float(np.mean(accs)) if accs else 0.0,
        "acc_std": float(np.std(accs)) if accs else 0.0,
    }
    if f1s:
        result["f1_mean"] = float(np.mean(f1s))
        result["f1_std"] = float(np.std(f1s))
    else:
        result["f1_mean"] = None
        result["f1_std"] = None
    return result


def evaluate_by_task(predictions: List[Dict]) -> Dict[str, Dict]:
    """Evaluate predictions grouped by task."""
    task_predictions: Dict[str, List[Dict]] = {}
    for p in predictions:
        task = p.get("task", "unknown")
        task_predictions.setdefault(task, []).append(p)

    results = {}
    for task, preds in task_predictions.items():
        y_true = np.array([p.get("label", 0) for p in preds])
        y_pred = np.array([p.get("prediction", None) for p in preds])
        # Use confidence as score; default 0 if missing
        y_score = np.array([p.get("confidence", 0.5) or 0.5 for p in preds])

        # Handle None predictions in y_pred
        y_pred_clean = np.array([v if v is not None else -1 for v in y_pred], dtype=float)

        metrics = compute_metrics(y_true, y_pred_clean, y_score)
        metrics["num_predictions"] = len(preds)

        # Bootstrap confidence intervals for accuracy and F1
        valid = ~np.isnan(y_pred_clean) & (y_pred_clean != -1) & ~pd.isna(y_score)
        if valid.sum() > 0:
            y_true_v = y_true[valid].astype(int)
            y_pred_v = y_pred_clean[valid].astype(int)
            bs = bootstrap_metrics(y_true_v, y_pred_v, y_score[valid].astype(float))
            metrics["accuracy"] = {"mean": bs["acc_mean"], "std": bs["acc_std"]}
            metrics["f1"] = {"mean": bs["f1_mean"], "std": bs["f1_std"]}

        results[task] = metrics

    return results


def evaluate_overall(predictions: List[Dict]) -> Dict[str, Any]:
    """Evaluate across all tasks."""
    y_true = np.array([p.get("label", 0) for p in predictions])
    y_pred = np.array([p.get("prediction", None) for p in predictions])
    y_score = np.array([p.get("confidence", 0.5) or 0.5 for p in predictions])
    y_pred_clean = np.array([v if v is not None else -1 for v in y_pred], dtype=float)

    metrics = compute_metrics(y_true, y_pred_clean, y_score)

    # Bootstrap
    valid = ~np.isnan(y_pred_clean) & (y_pred_clean != -1) & ~pd.isna(y_score)
    if valid.sum() > 0:
        y_true_v = y_true[valid].astype(int)
        y_pred_v = y_pred_clean[valid].astype(int)
        bs = bootstrap_metrics(y_true_v, y_pred_v, y_score[valid].astype(float))
        metrics["accuracy"] = {"mean": bs["acc_mean"], "std": bs["acc_std"]}
        metrics["f1"] = {"mean": bs["f1_mean"], "std": bs["f1_std"]}

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate EHRSHOT predictions")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to all_predictions.json")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save score JSONs (default: same dir as predictions)")
    args = parser.parse_args()

    predictions = load_predictions(args.predictions)
    print(f"Loaded {len(predictions)} predictions")

    # Per-task evaluation
    task_results = evaluate_by_task(predictions)
    overall = evaluate_overall(predictions)

    def _fmt_bootstrap(val, fmt=".4f"):
        """Format a bootstrap metric (mean±std dict or raw float)."""
        if isinstance(val, dict):
            m = val.get("mean")
            s = val.get("std")
            if m is None:
                return "N/A"
            return f"{m:{fmt}} ± {s:{fmt}}"
        if val is None:
            return "N/A"
        return f"{val:{fmt}}"

    # Print results
    for task, metrics in task_results.items():
        print(f"\n{'='*50}")
        print(f"TASK: {task}")
        print(f"{'='*50}")
        print(f"  Samples:       {metrics.get('num_predictions', '?')}")
        print(f"  Valid:         {metrics.get('num_samples', '?')}  "
              f"(pos={metrics.get('num_positive', 0)}, neg={metrics.get('num_negative', 0)})")
        print(f"  Prevalence:    {metrics.get('prevalence', 0):.4f}  "
              f"Prediction rate: {metrics.get('prediction_rate', 0):.4f}")
        print(f"  --- Primary (threshold-independent) ---")
        print(f"  AUROC:         {metrics.get('auroc', 0):.4f}")
        print(f"  AUPRC:         {metrics.get('auprc', 0):.4f}")
        print(f"  --- Threshold-dependent ---")
        print(f"  Accuracy:      {_fmt_bootstrap(metrics.get('accuracy', 0))}")
        print(f"  Sensitivity:   {metrics.get('sensitivity', 0):.4f}")
        print(f"  Specificity:   {metrics.get('specificity', 0):.4f}")
        print(f"  PPV:           {metrics.get('ppv', 0):.4f}")
        print(f"  NPV:           {metrics.get('npv', 0):.4f}")
        print(f"  F1:            {_fmt_bootstrap(metrics.get('f1'))}")
        print(f"  MCC:           {metrics.get('mcc', 0):.4f}")
        cm = metrics.get("confusion_matrix", {})
        print(f"  CM: TN={cm.get('TN')}, FP={cm.get('FP')}, FN={cm.get('FN')}, TP={cm.get('TP')}")

    acc_ov = overall.get('accuracy', 0)
    acc_ov_str = _fmt_bootstrap(acc_ov) if isinstance(acc_ov, dict) else f"{acc_ov:.4f}"
    f1_ov = overall.get('f1')
    f1_ov_str = _fmt_bootstrap(f1_ov) if isinstance(f1_ov, dict) else (f"{f1_ov:.4f}" if f1_ov is not None else "N/A")

    print(f"\n{'='*50}")
    print(f"OVERALL")
    print(f"{'='*50}")
    print(f"  AUROC:         {overall.get('auroc', 0):.4f}")
    print(f"  AUPRC:         {overall.get('auprc', 0):.4f}")
    print(f"  Accuracy:      {acc_ov_str}")
    print(f"  F1:            {f1_ov_str}")

    # Save scores
    output_dir = args.output_dir or os.path.dirname(args.predictions)
    os.makedirs(output_dir, exist_ok=True)

    scores = {"per_task": task_results, "overall": overall}

    for key, data in scores.items():
        path = os.path.join(output_dir, f"ehrshot_{key}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # Also write a per_file summary
    per_file = []
    for p in predictions:
        per_file.append({
            "patient_id": p.get("patient_id"),
            "prediction_time": p.get("prediction_time"),
            "task": p.get("task"),
            "label": p.get("label"),
            "prediction": p.get("prediction"),
            "confidence": p.get("confidence"),
            "correct": p.get("prediction") == p.get("label") if p.get("prediction") is not None else False,
        })
    per_file_path = os.path.join(output_dir, "ehrshot_per_file.json")
    with open(per_file_path, "w") as f:
        json.dump(per_file, f, indent=2, ensure_ascii=False)

    print(f"\nScores saved to {output_dir}/")
    print(f"  ehrshot_per_task.json")
    print(f"  ehrshot_overall.json")
    print(f"  ehrshot_per_file.json")


if __name__ == "__main__":
    main()

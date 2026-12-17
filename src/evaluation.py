"""Metrics with failure (success=0) treated as the positive class."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, brier_score_loss, confusion_matrix)

def calculate_metrics(y_true, p_success, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    p_success = np.asarray(p_success, dtype=float)
    # Model probability is P(success); convert to P(failure).
    p_failure = 1.0 - p_success
    y_pred_failure = (p_failure >= threshold).astype(int)
    y_true_failure = (y_true == 0).astype(int)
    out = {
        "accuracy": accuracy_score(y_true_failure, y_pred_failure),
        "precision_failure": precision_score(y_true_failure, y_pred_failure, zero_division=0),
        "recall_failure": recall_score(y_true_failure, y_pred_failure, zero_division=0),
        "f1_failure": f1_score(y_true_failure, y_pred_failure, zero_division=0),
        "mcc": matthews_corrcoef(y_true_failure, y_pred_failure),
        "brier_failure": brier_score_loss(y_true_failure, p_failure),
    }
    out["roc_auc_failure"] = (roc_auc_score(y_true_failure, p_failure)
                              if len(np.unique(y_true_failure)) == 2 else float("nan"))
    tn, fp, fn, tp = confusion_matrix(y_true_failure, y_pred_failure, labels=[0,1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return out

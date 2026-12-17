"""Baseline/adaptive decision summaries; do not interpret as live-agent gains."""
import pandas as pd
from .coordination import choose_action

def summarize_policy(y_true, p_success, high=.80, medium=.50):
    y = pd.Series(y_true).reset_index(drop=True)
    p = pd.Series(p_success)
    actions = [choose_action(float(v), high, medium).action for v in p]
    out = pd.DataFrame({"actual_success": y, "p_success": p, "action": actions})
    return out.groupby("action").agg(
        interactions=("actual_success", "size"),
        observed_success_rate=("actual_success", "mean"),
        mean_predicted_success=("p_success", "mean")
    ).reset_index()

"""Descriptive behavioural summaries. These are not causal estimates."""
import pandas as pd

def summarize_behaviour(df):
    summaries = {}
    for col in ["agent_type", "task_domain", "collaboration_mode", "model_backend"]:
        if col in df.columns:
            summaries[col] = (df.groupby(col, dropna=False)["success"]
                                .agg(interactions="count", success_rate="mean")
                                .reset_index())
    return summaries

"""Leakage-aware preprocessing for interaction-level reliability prediction."""
from __future__ import annotations
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

TARGET = "success"
POST_OUTCOME = {
    "success", "partial_success_score", "hallucination_flag", "human_override",
    "outcome_summary", "latency_seconds", "energy_consumption_kwh", "cost_usd",
    "conflict_score", "iteration_count"
}
IDENTIFIERS = {"interaction_id", "timestamp", "agent_id", "task_description", "agents_involved",
               "tools_used", "steps_taken"}

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Required target column '{TARGET}' was not found.")
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)
    if df.empty:
        raise ValueError("No rows with a binary success target (0/1) were found.")
    return df

def select_pre_execution_features(df: pd.DataFrame):
    """Conservative features assumed available before execution."""
    excluded = POST_OUTCOME | IDENTIFIERS
    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No eligible pre-execution features found.")
    X = df[feature_cols].copy()
    # Avoid silently learning from free-text summaries or high-cardinality IDs.
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].fillna("Unknown").astype(str)
    y = df[TARGET].astype(int)
    return X, y, feature_cols

def build_preprocessor(X: pd.DataFrame):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])

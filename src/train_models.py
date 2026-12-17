"""Train baseline classifiers with train-only preprocessing."""
from __future__ import annotations
import warnings
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.base import clone
from .preprocessing import build_preprocessor
from .evaluation import calculate_metrics

def get_models(seed=42):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced", random_state=seed,
                                                n_jobs=-1),
        "SVM": SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced",
                   random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4,
                             early_stopping=True, max_iter=300, random_state=seed)
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=seed, n_jobs=-1
        )
    except Exception:
        warnings.warn("XGBoost unavailable; skipping it. Install xgboost to include this model.")
    return models

def train_and_evaluate(X, y, seed=42, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    pre = build_preprocessor(X_train)
    results, fitted, predictions = [], {}, {}
    for name, model in get_models(seed).items():
        pipe = Pipeline([("preprocess", clone(pre)), ("model", model)])
        pipe.fit(X_train, y_train)
        p_success = pipe.predict_proba(X_test)[:, 1]
        metrics = calculate_metrics(y_test, p_success)
        metrics["model"] = name
        results.append(metrics)
        fitted[name] = pipe
        predictions[name] = p_success
    import pandas as pd
    return pd.DataFrame(results).set_index("model"), fitted, (X_test, y_test, predictions)

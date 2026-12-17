"""End-to-end training, behavioural analysis, and policy simulation."""
import argparse, json
from pathlib import Path
import pandas as pd
import joblib
from .preprocessing import load_data, select_pre_execution_features
from .train_models import train_and_evaluate
from .behavioural_analytics import summarize_behaviour
from .experiments import summarize_policy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=.2)
    parser.add_argument("--demo", action="store_true", help="Label outputs as synthetic demonstration.")
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)
    X, y, features = select_pre_execution_features(df)
    metrics, models, test = train_and_evaluate(X, y, args.seed, args.test_size)
    X_test, y_test, preds = test
    metrics.to_csv(out / "reliability_metrics.csv")
    best_name = metrics["roc_auc_failure"].astype(float).idxmax()
    best_model = models[best_name]
    joblib.dump(best_model, out / f"best_model_{best_name}.joblib")
    best_p = preds[best_name]
    pred_df = pd.DataFrame({"actual_success": y_test.to_numpy(),
                            "predicted_success_probability": best_p,
                            "predicted_failure_probability": 1-best_p})
    pred_df.to_csv(out / "test_predictions.csv", index=False)
    summaries = summarize_behaviour(df)
    for name, table in summaries.items():
        table.to_csv(out / f"behaviour_{name}.csv", index=False)
    policy = summarize_policy(y_test.to_numpy(), best_p)
    policy.to_csv(out / "adaptive_policy_simulation.csv", index=False)
    metadata = {"rows": len(df), "features": features, "target": "success",
                "best_model_by_failure_ROC_AUC": best_name,
                "synthetic_demo": bool(args.demo),
                "warning": "Policy output is a simulation over held-out records, not live-agent execution."}
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(metrics.to_string())
    print(f"\nSaved outputs to: {out.resolve()}")
if __name__ == "__main__":
    main()

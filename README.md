# Agentic AI Reliability Prediction and Adaptive Coordination

A reproducible research prototype for behavioural analytics, ML-based reliability prediction, and reliability-guided coordination in heterogeneous multi-agent workflows.

## What is included
- CSV preprocessing and leakage-aware feature selection
- Logistic Regression, Random Forest, SVM, XGBoost (optional), and MLP classifiers
- Evaluation: accuracy, precision, recall, F1, ROC-AUC, MCC, Brier score, confusion matrix
- Baseline vs reliability-guided adaptive *simulation* using the interaction dataset
- Agent-role behavioural summaries and ablation experiment scaffold
- Optional LangGraph workflow and optional LangSmith tracing hooks
- Framework adapter interfaces for LangChain, AutoGen, and CrewAI experiments

> Research integrity: the baseline/adaptive simulator is a controlled prototype, not evidence of measured performance by live LangChain, AutoGen, or CrewAI agents. The adapters are integration points. Actual framework comparisons require executing equivalent tasks through each framework and logging their real outcomes. Do not report simulated outputs as empirical framework results.

## Quick start
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place the Kaggle CSV in `data/raw/ai_multi_agent_interactions_2026.csv`, then run:

```bash
python -m src.run_pipeline --data data/raw/ai_multi_agent_interactions_2026.csv
```

The pipeline creates model metrics, predictions, behavioural summaries, and baseline/adaptive simulation results under `results/`.

If no dataset is available, generate a clearly labelled synthetic demonstration dataset:

```bash
python -m src.make_demo_data --output data/demo_interactions.csv --rows 2000
python -m src.run_pipeline --data data/demo_interactions.csv --demo
```

## Dataset schema
The pipeline recognizes the following fields where present:
`interaction_id`, `timestamp`, `agent_id`, `agent_type`, `task_domain`, `task_description`, `collaboration_mode`, `agents_involved`, `tools_used`, `steps_taken`, `success`, `partial_success_score`, `hallucination_flag`, `conflict_score`, `energy_consumption_kwh`, `latency_seconds`, `cost_usd`, `model_backend`, `human_override`, `outcome_summary`, `iteration_count`.

The target is `success` (1 = successful interaction, 0 = failed interaction). For failure-focused metrics, failure is treated as the positive class. The classifier therefore reports metrics with `pos_label=0`.

## Leakage controls
The default pre-execution model excludes post-execution/outcome variables, including `success`, `partial_success_score`, `hallucination_flag`, `human_override`, `outcome_summary`, `latency_seconds`, `energy_consumption_kwh`, and `cost_usd`. `conflict_score` and `iteration_count` are also excluded from the default pre-execution feature set because they may only become available during or after execution. You may add time-available dynamic features for an explicitly defined in-execution prediction task, but must document the prediction time.

The default split is stratified and held out. For repeated interactions from the same task/agent, consider grouped or temporal splitting to avoid leakage. All preprocessing is fitted on training data only.

## Optional integrations
- **LangGraph:** install the optional package and use `src/integrations/langgraph_flow.py`.
- **LangSmith:** set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` only if you have an account/key. Never commit secrets.
- **LangChain / AutoGen / CrewAI:** adapters in `src/framework_adapters/` define a common event contract. Implement actual framework-specific execution in separate experiment scripts before claiming a live comparison.

## Repository layout
```text
src/
  preprocessing.py
  train_models.py
  evaluation.py
  behavioural_analytics.py
  coordination.py
  experiments.py
  run_pipeline.py
  make_demo_data.py
  integrations/
  framework_adapters/
configs/
data/raw/
data/processed/
results/
tests/
```

## Reproducibility checklist
Record dataset version/license, task IDs, model and package versions, random seeds, train/validation/test split, thresholds, model hyperparameters, retry limits, and all framework-specific deviations. Report mean ± SD and confidence intervals across repeated independent runs. Use paired statistical tests only when runs/tasks are genuinely matched.

## Citation
1. Aamir, M. AI Multi-Agent Systems Interaction Dataset 2026. https://www.kaggle.com/datasets/aamir28/ai-multi-agent-systems-interaction-dataset-2026 (2026). Accessed: 2026-12-17.

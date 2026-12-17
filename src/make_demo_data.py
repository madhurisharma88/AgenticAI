"""Generate synthetic interaction data for a software smoke test only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/demo_interactions.csv")
    p.add_argument("--rows", type=int, default=2000)
    a = p.parse_args()
    rng = np.random.default_rng(42); n = a.rows
    roles = rng.choice(["Research","Planning","Coding","Validation","Decision"], n)
    domains = rng.choice(["healthcare","software","research","finance"], n)
    modes = rng.choice(["Solo","Pair","Swarm","Hierarchical","Debate"], n)
    backend = rng.choice(["model_A","model_B","model_C"], n)
    z = (roles == "Validation")*.25 + (modes == "Hierarchical")*.18 - (domains == "software")*.12
    p_success = 1/(1+np.exp(-(1.7+z)))
    success = rng.binomial(1, p_success)
    df = pd.DataFrame({
        "interaction_id": [f"DEMO_{i:06d}" for i in range(n)],
        "agent_type": roles, "task_domain": domains,
        "collaboration_mode": modes, "model_backend": backend,
        "success": success,
        "partial_success_score": rng.random(n),
        "hallucination_flag": rng.binomial(1,.08,n),
        "conflict_score": rng.random(n), "iteration_count": rng.integers(1,8,n),
        "latency_seconds": rng.gamma(3,12,n),
        "energy_consumption_kwh": rng.gamma(2,2,n),
        "cost_usd": rng.gamma(2,.5,n),
        "human_override": rng.binomial(1,.04,n),
        "outcome_summary": ["synthetic example"]*n
    })
    path = Path(a.output); path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Wrote {n} synthetic rows to {path}. These are not empirical research data.")
if __name__ == "__main__": main()

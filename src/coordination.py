"""Reliability-guided coordination policy and transparent simulator."""
from dataclasses import dataclass, asdict

@dataclass
class CoordinationDecision:
    reliability_level: str
    action: str
    reason: str

def choose_action(p_success: float, high: float = .80, medium: float = .50,
                  alternative_available: bool = True) -> CoordinationDecision:
    if p_success >= high:
        return CoordinationDecision("High", "continue", "Predicted success probability is high.")
    if p_success >= medium:
        return CoordinationDecision("Medium", "monitor_and_validate",
                                     "Intermediate reliability warrants additional validation.")
    if alternative_available:
        return CoordinationDecision("Low", "consider_reassignment",
                                     "Low predicted reliability; assess a compatible alternative.")
    return CoordinationDecision("Low", "recover_or_escalate",
                                 "Low predicted reliability and no alternative agent is available.")

def simulate_adaptive_policy(df, p_success, high=.80, medium=.50):
    """Illustrative policy simulation on held-out rows; does not execute real agents."""
    rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        d = choose_action(float(p_success[idx]), high, medium)
        rows.append({"row_index": idx, "actual_success": int(row["success"]),
                     "p_success": float(p_success[idx]), **asdict(d)})
    return rows

"""Common event contract for instrumenting real framework executions."""
from dataclasses import dataclass, asdict
from typing import Optional

@dataclass
class AgentExecutionEvent:
    run_id: str
    framework: str
    task_id: str
    agent_id: str
    agent_role: str
    event_type: str
    success: Optional[int] = None
    latency_seconds: Optional[float] = None
    tool_name: Optional[str] = None
    error_type: Optional[str] = None
    token_count: Optional[int] = None

    def to_dict(self):
        return asdict(self)

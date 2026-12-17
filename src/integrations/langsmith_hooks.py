"""Optional LangSmith configuration. No API key is embedded in this project."""
import os

def configure_langsmith(project="agentic-reliability-research"):
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", project)
    if not os.getenv("LANGCHAIN_API_KEY"):
        raise RuntimeError("Set LANGCHAIN_API_KEY in your environment; never commit it.")
    return "LangSmith environment configured. Traces appear when instrumented LangChain calls run."

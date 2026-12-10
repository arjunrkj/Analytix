from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext

from config import settings
from tools.data_analyzer import analyze_dataset


def analyze_session_dataset_tool(tool_context: ToolContext) -> dict[str, Any]:
    """Clean raw.csv from session.state['dataset_path'], compute KPIs, profile columns, and save analysis_payload."""
    return analyze_dataset(tool_context=tool_context)


def create_data_analyst_agent(model_name: str | None = None) -> LlmAgent:
    return LlmAgent(
        name="data_analyst_agent",
        model=model_name or settings.adk_model,
        description="Reads dataset_path from session.state, cleans data, computes KPIs, profiles columns, and writes compact analysis_payload.",
        instruction=(
            "You are Agent 2 (Data Analyst Agent).\n"
            "Call `analyze_session_dataset_tool` immediately to read `dataset_path` from `session.state`, "
            "clean missing/duplicate rows, profile every column (`temporal`, `continuous_numeric`, `categorical`, `cardinality`, `is_part_of_whole`), "
            "compute summary KPIs, and save the pre-aggregated chart-ready JSON into `session.state['analysis_payload']`.\n"
            "Return a brief confirmation of the computed KPIs and available chart candidates."
        ),
        tools=[analyze_session_dataset_tool],
    )


def run_data_analyst_step(state: dict[str, Any]) -> dict[str, Any]:
    """Deterministic equivalent of Agent 2 using the exact same analyze_dataset tool."""

    class _StateCtx:
        def __init__(self, backing: dict[str, Any]) -> None:
            self.state = backing

    ctx = _StateCtx(state)
    return analyze_dataset(tool_context=ctx)

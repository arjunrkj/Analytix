from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any, AsyncGenerator

from google.adk.agents import SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.dashboard_architect_agent import (
    build_deterministic_dashboard_spec,
    create_dashboard_architect_agent,
    enforce_chart_selection_rules,
)
from agents.data_analyst_agent import create_data_analyst_agent, run_data_analyst_step
from agents.data_fetcher_agent import create_data_fetcher_agent, run_data_fetcher_step
from config import DATA_SESSIONS_DIR, settings
from schemas import DashboardPlan, DashboardSpec, PromptQualityReport, SampleInfo


APP_NAME = "multi_agent_analysis"
USER_ID = "default_user"


def create_root_pipeline(model_name: str | None = None) -> SequentialAgent:
    """Create the 3-agent ADK SequentialAgent pipeline."""
    return SequentialAgent(
        name="analysis_pipeline",
        sub_agents=[
            create_data_fetcher_agent(model_name=model_name),
            create_data_analyst_agent(model_name=model_name),
            create_dashboard_architect_agent(model_name=model_name),
        ],
    )


def _initial_state(session_id: str, max_rows: int) -> dict[str, Any]:
    raw_csv = DATA_SESSIONS_DIR / session_id / "raw.csv"
    return {
        "session_id": session_id,
        "max_rows": max_rows,
        "has_uploaded_csv": raw_csv.exists(),
        "dataset_path": str(raw_csv) if raw_csv.exists() else "",
        "source_description": "",
        "schema_summary": [],
        "sample_info": {},
        "prompt_quality": {},
        "analysis_payload": {},
    }


def _finalize_spec_from_state(state: dict[str, Any], execution_mode: str) -> DashboardSpec:
    raw_spec = state.get("dashboard_spec")
    analysis_payload = state.get("analysis_payload") or {}
    if not raw_spec:
        spec = build_deterministic_dashboard_spec(state)
        return spec.model_copy(update={"execution_mode": execution_mode})

    if isinstance(raw_spec, str):
        parsed = json.loads(raw_spec)
    elif isinstance(raw_spec, dict):
        parsed = raw_spec
    elif isinstance(raw_spec, (DashboardSpec, DashboardPlan)):
        parsed = raw_spec.model_dump()
    else:
        parsed = dict(raw_spec)

    # Hydrate chart data from analysis_payload.chart_candidates when Agent 3 outputs DashboardPlan
    candidates: dict[str, dict[str, Any]] = analysis_payload.get("chart_candidates", {})
    hydrated_charts: list[dict[str, Any]] = []
    for ch in parsed.get("charts", []):
        ch_dict = dict(ch)
        cand_key = ch_dict.pop("candidate_key", "")
        if not ch_dict.get("data"):
            cand = candidates.get(cand_key) if cand_key else None
            if cand is None:
                for c_val in candidates.values():
                    if c_val.get("x_key") == ch_dict.get("x_key") and c_val.get("y_keys") == ch_dict.get("y_keys"):
                        cand = c_val
                        break
            if cand is not None:
                ch_dict["data"] = cand.get("data", [])
        hydrated_charts.append(ch_dict)
    parsed["charts"] = hydrated_charts

    # Ensure required top-level context fields are populated from session.state
    parsed.setdefault("session_id", state.get("session_id", ""))
    if not parsed.get("source_description"):
        parsed["source_description"] = state.get("source_description", "")
    if not parsed.get("sample_info") and state.get("sample_info"):
        parsed["sample_info"] = state["sample_info"]
    if not parsed.get("prompt_quality") and state.get("prompt_quality"):
        parsed["prompt_quality"] = state["prompt_quality"]
    parsed["execution_mode"] = execution_mode

    spec = DashboardSpec.model_validate(parsed)
    return enforce_chart_selection_rules(spec, analysis_payload)


async def stream_analysis_pipeline(
    prompt: str,
    session_id: str | None = None,
    max_rows: int = 500,
    use_llm: bool = True,
) -> AsyncGenerator[dict[str, Any], None]:
    """Run the 3-agent pipeline and yield structured progress events for SSE / CLI / UI."""
    sid = session_id or uuid.uuid4().hex[:12]
    state = _initial_state(sid, max_rows)

    should_use_llm = bool(use_llm and settings.has_llm_credentials())

    if should_use_llm:
        api_key = settings.resolved_api_key()
        os.environ.setdefault("GOOGLE_API_KEY", api_key)

        candidate_models = list(dict.fromkeys([settings.adk_model, *settings.adk_fallback_models]))
        agent_labels = {
            "data_fetcher_agent": ("agent_1", "Agent 1: Data Acquisition & Prompt Check"),
            "data_analyst_agent": ("agent_2", "Agent 2: Statistical Analysis & Profiling"),
            "dashboard_architect_agent": ("agent_3", "Agent 3: Visualization Architect"),
        }
        last_exc: Exception | None = None

        for attempt_idx, model_name in enumerate(candidate_models):
            session_service = InMemorySessionService()
            attempt_sid = sid if attempt_idx == 0 else f"{sid}_{attempt_idx}"
            attempt_state = _initial_state(sid, max_rows)
            await session_service.create_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=attempt_sid,
                state=attempt_state,
            )
            runner = Runner(
                agent=create_root_pipeline(model_name=model_name),
                app_name=APP_NAME,
                session_service=session_service,
            )

            content = types.Content(role="user", parts=[types.Part(text=prompt)])
            seen_order: list[str] = []
            completed_agents: set[str] = set()

            try:
                async for event in runner.run_async(
                    user_id=USER_ID,
                    session_id=attempt_sid,
                    new_message=content,
                ):
                    author = getattr(event, "author", None)
                    if author in agent_labels and author not in seen_order:
                        if seen_order:
                            prev = seen_order[-1]
                            if prev not in completed_agents:
                                p_key, p_label = agent_labels[prev]
                                completed_agents.add(prev)
                                yield {"event": "agent_completed", "stage": p_key, "agent": prev, "message": f"Completed {p_label}"}
                        seen_order.append(author)
                        key, label = agent_labels[author]
                        yield {"event": "agent_started", "stage": key, "agent": author, "message": f"Running {label}..."}

                final_session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=attempt_sid)
                final_state = dict(final_session.state) if final_session else attempt_state

                if not final_state.get("dataset_path"):
                    await asyncio.to_thread(run_data_fetcher_step, prompt, final_state)
                if not final_state.get("analysis_payload"):
                    await asyncio.to_thread(run_data_analyst_step, final_state)

                for agent_name, (stage_key, label) in agent_labels.items():
                    if agent_name not in completed_agents:
                        completed_agents.add(agent_name)
                        yield {"event": "agent_completed", "stage": stage_key, "agent": agent_name, "message": f"Completed {label}"}

                spec = _finalize_spec_from_state(final_state, execution_mode="adk_llm")
                yield {"event": "pipeline_completed", "stage": "done", "dashboard": spec.model_dump()}
                return
            except Exception as exc:
                last_exc = exc
                err_text = str(exc)
                is_transient = any(code in err_text for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
                if is_transient and attempt_idx < len(candidate_models) - 1:
                    next_model = candidate_models[attempt_idx + 1]
                    yield {
                        "event": "warning",
                        "stage": "retry",
                        "message": f"{model_name} temporarily busy (503/429); switching to {next_model}...",
                    }
                    await asyncio.sleep(1.5)
                    continue
                break

        yield {
            "event": "warning",
            "stage": "fallback",
            "message": f"ADK LLM run encountered an issue ({last_exc}); continuing with local deterministic pipeline.",
        }

    # Local deterministic mode (exercises the exact same 3-stage session.state contract)
    yield {"event": "agent_started", "stage": "agent_1", "agent": "data_fetcher_agent", "message": "Running Agent 1: Data Acquisition & Prompt Check..."}
    fetcher_res = await asyncio.to_thread(run_data_fetcher_step, prompt, state)
    yield {
        "event": "agent_completed",
        "stage": "agent_1",
        "agent": "data_fetcher_agent",
        "message": f"Agent 1 ready: {fetcher_res.get('source_description', '')}",
        "prompt_quality": state.get("prompt_quality"),
        "sample_info": state.get("sample_info"),
    }

    yield {"event": "agent_started", "stage": "agent_2", "agent": "data_analyst_agent", "message": "Running Agent 2: Statistical Analysis & Profiling..."}
    analyst_res = await asyncio.to_thread(run_data_analyst_step, state)
    yield {
        "event": "agent_completed",
        "stage": "agent_2",
        "agent": "data_analyst_agent",
        "message": f"Agent 2 profiled {analyst_res.get('row_count', 0)} rows and {len(analyst_res.get('available_chart_candidates', []))} chart candidates.",
    }

    yield {"event": "agent_started", "stage": "agent_3", "agent": "dashboard_architect_agent", "message": "Running Agent 3: Visualization Architect..."}
    spec = await asyncio.to_thread(build_deterministic_dashboard_spec, state)
    yield {"event": "agent_completed", "stage": "agent_3", "agent": "dashboard_architect_agent", "message": f"Agent 3 designed {len(spec.charts)} validated charts."}
    yield {"event": "pipeline_completed", "stage": "done", "dashboard": spec.model_dump()}


async def run_analysis_pipeline(
    prompt: str,
    session_id: str | None = None,
    max_rows: int = 500,
    use_llm: bool = True,
) -> DashboardSpec:
    """Execute the 3-agent pipeline and return the final validated DashboardSpec."""
    final_dashboard: dict[str, Any] | None = None
    async for evt in stream_analysis_pipeline(
        prompt=prompt,
        session_id=session_id,
        max_rows=max_rows,
        use_llm=use_llm,
    ):
        if evt.get("event") == "pipeline_completed":
            final_dashboard = evt["dashboard"]

    if final_dashboard is None:
        raise RuntimeError("Pipeline completed without producing a DashboardSpec.")
    return DashboardSpec.model_validate(final_dashboard)

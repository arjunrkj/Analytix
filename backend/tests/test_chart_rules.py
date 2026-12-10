from __future__ import annotations

from pathlib import Path

import pandas as pd

from agents.dashboard_architect_agent import (
    build_deterministic_dashboard_spec,
    enforce_chart_selection_rules,
)
from agents.pipeline import _finalize_spec_from_state
from schemas import ChartPlan, ChartSpec, DashboardPlan, DashboardSpec, KPI
from tools.data_analyzer import analyze_dataset


def test_chart_rules_pick_pie_for_small_part_to_whole_and_histogram_for_distribution(tmp_path: Path) -> None:
    # 4 categories (<= 6) with additive Sales_USD -> should pick pie, plus histogram & time_series
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=24, freq="W").strftime("%Y-%m-%d"),
            "Region": ["North", "South", "East", "West"] * 6,
            "Sales_USD": [1200 + i * 50 for i in range(24)],
            "Margin_Pct": [18.0 + (i % 5) * 2.1 for i in range(24)],
        }
    )
    csv_path = tmp_path / "raw.csv"
    df.to_csv(csv_path, index=False)

    state: dict = {"session_id": "rules_ok", "dataset_path": str(csv_path), "domain": "general"}

    class _Ctx:
        def __init__(self, s):
            self.state = s

    analyze_dataset(tool_context=_Ctx(state))
    spec = build_deterministic_dashboard_spec(state)

    types = {c.type for c in spec.charts}
    assert "line" in types
    assert "histogram" in types
    assert "pie" in types


def test_chart_rules_reject_pie_when_cardinality_over_6(tmp_path: Path) -> None:
    # 9 categories (> 6) -> pie MUST NOT be allowed; bar must be chosen / enforced
    cats = [f"Category_{i}" for i in range(9)]
    df = pd.DataFrame(
        {
            "Category": cats * 3,
            "Revenue_USD": [500 + i * 25 for i in range(27)],
        }
    )
    csv_path = tmp_path / "raw.csv"
    df.to_csv(csv_path, index=False)

    state: dict = {"session_id": "rules_gt6", "dataset_path": str(csv_path), "domain": "general"}

    class _Ctx:
        def __init__(self, s):
            self.state = s

    analyze_dataset(tool_context=_Ctx(state))
    spec = build_deterministic_dashboard_spec(state)
    cat_charts = [c for c in spec.charts if c.x_key == "Category"]
    assert cat_charts
    assert cat_charts[0].type == "bar"

    # Also verify enforce_chart_selection_rules overrides an LLM-proposed invalid pie -> bar
    bad_spec = DashboardSpec(
        session_id="rules_gt6",
        title="Test",
        executive_summary="Test summary",
        kpis=[KPI(label="Rows", value="27")],
        charts=[
            ChartSpec(
                id="bad_pie",
                title="Invalid Pie",
                type="pie",
                x_key="Category",
                y_keys=["Total_Revenue_USD"],
                data=[],
                rationale="Initial LLM guess",
            )
        ],
    )
    fixed = enforce_chart_selection_rules(bad_spec, state["analysis_payload"])
    assert fixed.charts[0].type == "bar"
    assert "switched pie -> bar" in fixed.charts[0].rationale


def test_finalize_dashboard_plan_hydrates_data(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=10, freq="D").strftime("%Y-%m-%d"),
            "Close": [100 + i for i in range(10)],
        }
    )
    csv_path = tmp_path / "raw.csv"
    df.to_csv(csv_path, index=False)

    state: dict = {"session_id": "plan_test", "dataset_path": str(csv_path), "domain": "stock"}

    class _Ctx:
        def __init__(self, s):
            self.state = s

    analyze_dataset(tool_context=_Ctx(state))
    state["dashboard_spec"] = DashboardPlan(
        title="LLM Plan",
        executive_summary="Summary",
        kpis=[KPI(label="Latest Close", value="$109.00")],
        charts=[
            ChartPlan(
                id="c1",
                candidate_key="time_series",
                title="Close Over Time",
                type="area",
                x_key="Date",
                y_keys=["Close"],
                rationale="Temporal trend",
            )
        ],
    ).model_dump()

    spec = _finalize_spec_from_state(state, execution_mode="adk_llm")
    assert spec.execution_mode == "adk_llm"
    assert len(spec.charts[0].data) == 10
    assert spec.charts[0].data[0]["Close"] == 100.0


from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent

from config import settings
from schemas import (
    ChartSpec,
    DashboardPlan,
    DashboardSpec,
    KPI,
    PromptQualityReport,
    SampleInfo,
)


CHART_SELECTION_RULES = """
Chart Selection Logic (STRICTLY ENFORCED):
- `line` or `area`: ONLY when primary X-axis is `temporal` (trends over time).
- `histogram`: When showing frequency distribution of a single `continuous_numeric` variable (e.g., daily return distribution).
- `pie`: ONLY when showing part-to-whole composition of a `categorical` variable with <= 6 categories that sum meaningfully to a whole (`is_part_of_whole == true`).
- `bar`: When comparing `categorical` items with > 6 categories OR non-additive metrics.
- `scatter`: When comparing two `continuous_numeric` variables for correlation.
"""


def create_dashboard_architect_agent(model_name: str | None = None) -> LlmAgent:
    return LlmAgent(
        name="dashboard_architect_agent",
        model=model_name or settings.adk_model,
        description="Designs a strictly validated DashboardPlan from session.state['analysis_payload'].",
        instruction=(
            "You are Agent 3 (Visualization Architect Agent).\n"
            "Read the pre-aggregated `analysis_payload` from session state:\n"
            "- Source description: {source_description}\n"
            "- Sample info: {sample_info}\n"
            "- Prompt quality: {prompt_quality}\n"
            "- Analysis payload: {analysis_payload}\n\n"
            f"{CHART_SELECTION_RULES}\n"
            "Select 2 to 4 complementary charts from `analysis_payload.chart_candidates` and output a strictly valid `DashboardPlan` JSON.\n"
            "Set `candidate_key` to the exact key in `analysis_payload.chart_candidates` (e.g., 'time_series', 'histogram', 'scatter', or 'categorical_<col>'), "
            "and copy `x_key` and `y_keys` verbatim from that candidate. The backend will hydrate the exact pre-aggregated `data` array.\n"
            "Also author an executive-ready analysis report inside `DashboardPlan`:\n"
            "- `executive_summary`: cohesive 3-4 sentence narrative summarizing the dataset and headline story.\n"
            "- `key_findings`: 3-5 concrete, numbered/bullet findings citing exact KPI values, trends, distributions, or correlations.\n"
            "- `recommendations`: 2-4 practical follow-up analyses or decisions grounded in the findings.\n"
            "- `methodology_note`: concise note on sample rows, cleaning, and pre-aggregation.\n"
            "Include KPI cards from `analysis_payload.kpis` and a clear `rationale` on every chart explaining why its chart type fits the data profile."
        ),
        output_schema=DashboardPlan,
        output_key="dashboard_spec",
    )


def enforce_chart_selection_rules(
    spec: DashboardSpec,
    analysis_payload: dict[str, Any],
) -> DashboardSpec:
    """Validate and enforce Agent 3 chart-selection rules and hydrate data from chart_candidates."""
    candidates: dict[str, dict[str, Any]] = analysis_payload.get("chart_candidates", {})
    profiles = {p["name"]: p for p in analysis_payload.get("columns", [])}

    fixed_charts: list[ChartSpec] = []
    for chart in spec.charts[:4]:
        ctype = chart.type
        rationale = chart.rationale
        x_prof = profiles.get(chart.x_key)

        # Rule: pie ONLY if categorical with <= 6 categories AND is_part_of_whole
        if ctype == "pie":
            if x_prof is None or x_prof.get("semantic_type") != "categorical" or x_prof.get("cardinality", 99) > 6 or not x_prof.get("is_part_of_whole", False):
                ctype = "bar"
                rationale = f"{rationale} [Rule check: switched pie -> bar because '{chart.x_key}' does not satisfy <=6 additive part-to-whole categories.]"

        # Rule: histogram for continuous distribution (bin_range)
        if chart.x_key == "bin_range" and ctype != "histogram":
            ctype = "histogram"

        # Rule: temporal X-axis prefers line/area
        if x_prof and x_prof.get("semantic_type") == "temporal" and ctype not in {"line", "area", "bar"}:
            ctype = "line"

        # Hydrate exact pre-aggregated data if matching candidate exists
        data = chart.data
        for cand in candidates.values():
            if cand.get("x_key") == chart.x_key and cand.get("y_keys") == chart.y_keys:
                data = cand.get("data", data)
                break

        fixed_charts.append(
            ChartSpec(
                id=chart.id,
                title=chart.title,
                type=ctype,
                x_key=chart.x_key,
                y_keys=chart.y_keys,
                data=data,
                rationale=rationale,
                x_label=chart.x_label or chart.x_key.replace("_", " "),
                y_label=chart.y_label or ", ".join(chart.y_keys).replace("_", " "),
            )
        )

    return spec.model_copy(update={"charts": fixed_charts})


def build_deterministic_dashboard_spec(state: dict[str, Any]) -> DashboardSpec:
    """Build a DashboardSpec directly from analysis_payload using the exact Chart Selection Rules."""
    analysis_payload: dict[str, Any] = state.get("analysis_payload", {})
    source_description: str = state.get("source_description", "Sample Dataset")
    sample_info_raw = state.get("sample_info")
    prompt_quality_raw = state.get("prompt_quality")
    session_id = str(state.get("session_id", analysis_payload.get("session_id", "")))
    domain = str(analysis_payload.get("domain", "general"))

    candidates: dict[str, dict[str, Any]] = analysis_payload.get("chart_candidates", {})
    charts: list[ChartSpec] = []

    if "time_series" in candidates:
        ts = candidates["time_series"]
        c_type = ts.get("recommended_type", "line")
        charts.append(
            ChartSpec(
                id="chart_time_series",
                title=f"{', '.join(ts['y_keys']).replace('_', ' ')} Over Time",
                type=c_type,
                x_key=ts["x_key"],
                y_keys=ts["y_keys"],
                data=ts["data"],
                rationale=(
                    f"Selected '{c_type}' because '{ts['x_key']}' is a temporal dimension, "
                    "making continuous time-series movement and inflection points easy to read."
                ),
                x_label=ts["x_key"].replace("_", " "),
                y_label=", ".join(ts["y_keys"]).replace("_", " "),
            )
        )

    if "histogram" in candidates:
        hg = candidates["histogram"]
        target_col = hg.get("target_column", "Value")
        charts.append(
            ChartSpec(
                id="chart_histogram",
                title=f"{target_col.replace('_', ' ')} Distribution",
                type="histogram",
                x_key=hg["x_key"],
                y_keys=hg["y_keys"],
                data=hg["data"],
                rationale=(
                    f"Selected 'histogram' because '{target_col}' is a continuous numeric variable "
                    "and pre-binned counts reveal skewness, clustering, and tail outliers."
                ),
                x_label=f"{target_col.replace('_', ' ')} (bins)",
                y_label="Frequency (count)",
            )
        )

    for key, cat in candidates.items():
        if not key.startswith("categorical_"):
            continue
        if len(charts) >= 4:
            break
        rec_type = cat["recommended_type"]
        cat_col = cat["category_column"]
        card = cat["cardinality"]
        is_pow = cat["is_part_of_whole"]
        rationale = (
            f"Selected 'pie' because '{cat_col}' has {card} categories (<= 6) representing additive part-to-whole shares."
            if rec_type == "pie"
            else f"Selected 'bar' because '{cat_col}' has {card} categories or non-additive metrics where bar length comparison is more accurate than pie slices."
        )
        charts.append(
            ChartSpec(
                id=f"chart_{key}",
                title=f"{cat['y_keys'][0].replace('_', ' ')} by {cat_col.replace('_', ' ')}",
                type=rec_type,
                x_key=cat["x_key"],
                y_keys=cat["y_keys"],
                data=cat["data"],
                rationale=rationale,
                x_label=cat_col.replace("_", " "),
                y_label=cat["y_keys"][0].replace("_", " "),
            )
        )

    if "scatter" in candidates and len(charts) < 4:
        sc = candidates["scatter"]
        r_val = sc.get("pearson_r", 0.0)
        charts.append(
            ChartSpec(
                id="chart_scatter",
                title=f"{sc['x_key'].replace('_', ' ')} vs {sc['y_keys'][0].replace('_', ' ')}",
                type="scatter",
                x_key=sc["x_key"],
                y_keys=sc["y_keys"],
                data=sc["data"],
                rationale=(
                    f"Selected 'scatter' to inspect correlation between two continuous numeric variables "
                    f"('{sc['x_key']}' and '{sc['y_keys'][0]}', Pearson r = {r_val})."
                ),
                x_label=sc["x_key"].replace("_", " "),
                y_label=sc["y_keys"][0].replace("_", " "),
            )
        )

    kpis = [KPI.model_validate(k) for k in analysis_payload.get("kpis", [])]
    if not kpis:
        kpis = [KPI(label="Rows Analyzed", value=str(analysis_payload.get("row_count", 0)))]

    summary_notes = analysis_payload.get("summary_notes", [])
    exec_summary = (
        f"Analyzed {analysis_payload.get('row_count', 0)} cleaned records across "
        f"{analysis_payload.get('column_count', 0)} columns for {source_description}. "
        + " ".join(summary_notes[:2])
    )

    findings: list[str] = []
    for k in kpis[:4]:
        delta_txt = f" ({k.delta})" if k.delta else ""
        findings.append(f"{k.label}: {k.value}{delta_txt}.")
    if "scatter" in candidates:
        sc = candidates["scatter"]
        findings.append(
            f"Observed Pearson correlation r = {sc.get('pearson_r', 0.0)} between "
            f"{sc['x_key']} and {sc['y_keys'][0]}."
        )
    if not findings:
        findings.append(f"Profiled {analysis_payload.get('row_count', 0)} records with {len(charts)} validated charts.")

    recommendations = [
        "Inspect outliers and distribution tails highlighted in the histogram/time-series views.",
        "Run a follow-up slice or peer comparison using a targeted prompt or uploaded CSV to validate drivers.",
    ]
    sample_note = sample_info_raw.get("sample_note", "") if isinstance(sample_info_raw, dict) else ""
    methodology_note = (
        f"3-Agent pipeline ({source_description}): {sample_note} "
        f"Cleaned {analysis_payload.get('row_count', 0)} rows "
        f"({analysis_payload.get('cleaned_rows_dropped', 0)} dropped) and pre-aggregated all series before visualization."
    ).strip()

    spec = DashboardSpec(
        session_id=session_id,
        title=f"{source_description} — Analytical Dashboard",
        executive_summary=exec_summary.strip(),
        key_findings=findings[:5],
        recommendations=recommendations,
        methodology_note=methodology_note,
        source_description=source_description,
        sample_info=SampleInfo.model_validate(sample_info_raw) if sample_info_raw else None,
        prompt_quality=PromptQualityReport.model_validate(prompt_quality_raw) if prompt_quality_raw else None,
        kpis=kpis[:6],
        charts=charts[:4],
        execution_mode="local_deterministic",
    )
    return enforce_chart_selection_rules(spec, analysis_payload)

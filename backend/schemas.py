from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


SemanticType = Literal["temporal", "continuous_numeric", "categorical", "identifier"]
ChartType = Literal["line", "area", "bar", "pie", "histogram", "scatter"]


class ColumnProfile(BaseModel):
    name: str
    semantic_type: SemanticType
    dtype: str
    cardinality: int = Field(ge=0)
    null_count: int = Field(ge=0)
    is_part_of_whole: bool = False
    sample_values: list[str] = Field(default_factory=list)


class PromptSuggestion(BaseModel):
    prompt: str = Field(..., description="Actionable alternate or refined prompt the user can click to run.")
    reason: str = Field(..., description="Why this alternate prompt gives better or complementary insight.")
    category: Literal["refined", "comparison", "deep_dive"] = "refined"


class PromptQualityReport(BaseModel):
    quality: Literal["clear", "broad", "ambiguous"] = "clear"
    feedback: str = ""
    detected_domain: Literal["stock", "demographics_health", "kaggle", "custom_csv", "general"] = "general"
    alternate_prompts: list[PromptSuggestion] = Field(default_factory=list)


class SampleInfo(BaseModel):
    total_rows_available: int = Field(ge=0)
    rows_loaded: int = Field(ge=0)
    sampled: bool = False
    sample_note: str = ""
    data_origin: str = "unknown"
    dataset_path: str = ""


class KPI(BaseModel):
    label: str
    value: str
    delta: str | None = None
    unit: str | None = None
    description: str | None = None


class ChartSpec(BaseModel):
    id: str
    title: str
    type: ChartType
    x_key: str
    y_keys: list[str] = Field(min_length=1)
    data: list[dict[str, Any]] = Field(default_factory=list)
    rationale: str = Field(..., description="Explanation of why this chart type fits the underlying data profile.")
    x_label: str = ""
    y_label: str = ""


class ChartPlan(BaseModel):
    """Lightweight chart selection schema for Agent 3 structured output (no raw data arrays)."""

    id: str
    candidate_key: str = Field(
        default="",
        description="Matching key in analysis_payload.chart_candidates (e.g., 'time_series', 'histogram', 'scatter').",
    )
    title: str
    type: ChartType
    x_key: str
    y_keys: list[str] = Field(min_length=1)
    rationale: str = Field(..., description="Explanation of why this chart type fits the underlying data profile.")
    x_label: str = ""
    y_label: str = ""


class DashboardPlan(BaseModel):
    """Strict Gemini structured-output schema for Agent 3 (no untyped dict objects)."""

    title: str
    executive_summary: str
    key_findings: list[str] = Field(
        default_factory=list,
        description="3 to 5 concise, data-backed findings citing numbers from analysis_payload.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="2 to 4 actionable next steps or analytical recommendations.",
    )
    methodology_note: str = Field(
        default="",
        description="Brief note summarizing sample bounds, data cleaning, and aggregation.",
    )
    kpis: list[KPI] = Field(default_factory=list, min_length=1, max_length=6)
    charts: list[ChartPlan] = Field(default_factory=list, min_length=1, max_length=4)


class AnalysisPayload(BaseModel):
    session_id: str
    domain: str
    row_count: int
    column_count: int
    cleaned_rows_dropped: int = 0
    columns: list[ColumnProfile]
    kpis: list[KPI]
    chart_candidates: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Pre-aggregated chart-ready series keyed by candidate id.",
    )
    summary_notes: list[str] = Field(default_factory=list)


class DashboardSpec(BaseModel):
    session_id: str = ""
    title: str
    executive_summary: str
    key_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    methodology_note: str = ""
    source_description: str = ""
    sample_info: SampleInfo | None = None
    prompt_quality: PromptQualityReport | None = None
    kpis: list[KPI] = Field(default_factory=list, min_length=1, max_length=6)
    charts: list[ChartSpec] = Field(default_factory=list, min_length=1, max_length=4)
    execution_mode: Literal["adk_llm", "local_deterministic"] = "adk_llm"

    @field_validator("charts")
    @classmethod
    def validate_chart_count(cls, v: list[ChartSpec]) -> list[ChartSpec]:
        if not v:
            raise ValueError("DashboardSpec must include at least 1 chart.")
        return v[:4]


class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=2, description="Natural-language analysis query.")
    session_id: str | None = Field(default=None, description="Optional existing session ID (e.g., from CSV upload).")
    max_rows: int = Field(default=500, ge=20, le=2000, description="Sample cap to keep downloads small and fast.")
    use_llm: bool = Field(default=True, description="Use Google ADK + Gemini when API key is available.")


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    rows_loaded: int
    total_rows_in_file: int
    sampled: bool
    columns: list[str]
    sample_note: str

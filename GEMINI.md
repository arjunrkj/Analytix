# GEMINI.md — Multi-Agent Data Analysis Workspace

## Overview
A full-stack agentic data-analysis and interactive dashboard application using **Python (Google ADK + FastAPI)** for the backend, a **Typer CLI** for terminal usage, and a **Streamlit** interactive frontend (with React + Vite + Recharts planned for a later phase).

## Repository Structure
```text
c:\multi-agent-analysis\
├── GEMINI.md
├── gemini-code-1796447202444.md
├── backend/
│   ├── .env.example
│   ├── requirements.txt
│   ├── config.py                     # Settings, model config, sample row guardrails
│   ├── schemas.py                    # Pydantic contracts (DashboardSpec, ChartSpec, PromptQualityReport, etc.)
│   ├── main.py                       # FastAPI endpoints (/api/analyze, /api/analyze/stream, /api/upload, /api/health)
│   ├── cli.py                        # Typer CLI with Rich live progress & HTML report export
│   ├── agents/
│   │   ├── pipeline.py               # ADK SequentialAgent root + Runner + InMemorySessionService + local deterministic fallback
│   │   ├── data_fetcher_agent.py     # Agent 1: Prompt clarity + alternate prompts + bounded sample fetcher
│   │   ├── data_analyst_agent.py     # Agent 2: Safe pandas/numpy cleaning, KPIs, profiling, chart candidates
│   │   └── dashboard_architect_agent.py # Agent 3: Strict DashboardSpec output & chart selection rule enforcement
│   ├── tools/
│   │   ├── data_fetcher.py           # yfinance stock sample, World Bank API sample, CSV loader, prompt coach
│   │   └── data_analyzer.py          # Column profiler, KPI calculator, pre-binned histogram/series builder
│   ├── utils/
│   │   └── html_export.py            # Standalone Plotly HTML report generator
│   ├── data/sessions/<session_id>/   # Per-session raw.csv and analysis_payload.json
│   └── tests/                        # Pytest suite (pipeline state handoff, chart rules, FastAPI endpoints)
└── frontend/
    ├── requirements.txt
    └── app.py                        # Streamlit workbench (SSE pipeline stepper, prompt coach, Plotly charts)
```

## Architectural Conventions
1. **3-Agent Pipeline via `session.state`:**
   - **Agent 1 (`data_fetcher_agent`):** Evaluates prompt clarity, produces `prompt_quality.alternate_prompts`, fetches *bounded sample data* (default `max_rows=500`), saves `backend/data/sessions/<session_id>/raw.csv`, and stores `dataset_path`, `source_description`, `schema_summary`, `sample_info`, and `prompt_quality` in `session.state`. Raw CSV rows are never dumped into LLM context.
   - **Agent 2 (`data_analyst_agent`):** Reads `dataset_path` from `session.state`, cleans/profiles columns (`temporal`, `continuous_numeric`, `categorical`, `identifier`, `is_part_of_whole`), computes KPIs, and writes pre-aggregated series to `session.state["analysis_payload"]`.
   - **Agent 3 (`dashboard_architect_agent`):** Reads `session.state["analysis_payload"]`, outputs strictly validated `DashboardSpec` JSON, and enforces chart selection rules (`line`/`area` for temporal, `histogram` for continuous distribution, `pie` ONLY for `<= 6` additive part-to-whole categories, `bar` for `> 6` categories or non-additive metrics, `scatter` for 2 continuous variables).
2. **Sample-Size Guardrails:** All external fetches (`yfinance`, World Bank API) and CSV uploads are capped via `max_rows` (default `500`, max `1000`) so experimentation stays fast and lightweight.
3. **LLM + Local Modes:** Set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in `backend/.env` to run live Google ADK + Gemini agents. Without an API key, the system runs the exact same 3-stage `session.state` pipeline in `local_deterministic` mode.

## Run & Test Commands

### 1. Backend Setup & Tests
```powershell
cd c:\multi-agent-analysis\backend
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Run FastAPI Backend
```powershell
cd c:\multi-agent-analysis\backend
.\.venv\Scripts\uvicorn.exe main:app --reload --port 8000
```

### 3. Run Typer CLI
```powershell
cd c:\multi-agent-analysis\backend
.\.venv\Scripts\python.exe cli.py "Last 2 years NVDA share analysis" --max-rows 500
.\.venv\Scripts\python.exe cli.py "Ethiopia child birth analysis" --export-html report.html
```

### 4. Run Streamlit Frontend (in a separate terminal)
```powershell
cd c:\multi-agent-analysis\frontend
.\.venv\Scripts\streamlit.exe run app.py
```

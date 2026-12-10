from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Analytix — Multi-Agent Data Analysis",
    page_icon="⚡",
    layout="wide",
)

THEME_PALETTE = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#E5E7EB"]

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top right, rgba(16, 185, 129, 0.08), transparent 45%),
                    radial-gradient(circle at bottom left, rgba(56, 189, 248, 0.07), transparent 45%),
                    #090D16;
      }
      .brand-kicker {
        display: inline-block;
        background: #111622;
        color: #10B981;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        padding: 5px 12px;
        border-radius: 6px;
        border: 1px solid rgba(16, 185, 129, 0.45);
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.14);
        margin-bottom: 6px;
      }
      .main-hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #F3F4F6;
        margin: 0.1rem 0 0.2rem 0;
        letter-spacing: -0.025em;
      }
      div[data-testid="stMetric"] {
        background: #111622;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid #10B981;
        border-radius: 10px;
        padding: 14px 16px;
      }
      div[data-testid="stForm"] {
        background: #111622;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 4px solid #10B981;
        border-radius: 10px;
        padding: 16px;
      }
      .stButton > button[kind="primary"],
      div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        border: 1px solid rgba(52, 211, 153, 0.5);
        color: #041E15;
        font-weight: 700;
      }
      .stButton > button[kind="primary"]:hover,
      div[data-testid="stDownloadButton"] > button:hover {
        background: #34D399;
        border-color: #6EE7B7;
        color: #041E15;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults: dict[str, Any] = {
        "prompt_input": "",
        "dashboard": None,
        "uploaded_session": None,
        "trigger_run": False,
        "sample_rows": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def set_prompt_and_run(new_prompt: str) -> None:
    st.session_state["prompt_input"] = new_prompt
    st.session_state["uploaded_session"] = None
    st.session_state["trigger_run"] = True


def check_backend_health(base_url: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=2.5) as client:
            r = client.get(f"{base_url}/api/health")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


@st.cache_resource
def ensure_local_backend(base_url: str) -> subprocess.Popen | None:
    """Auto-start FastAPI backend inside single-service cloud hosts (e.g., Streamlit Cloud)."""
    if not base_url.startswith(("http://127.0.0.1:8000", "http://localhost:8000")):
        return None
    if check_backend_health(base_url) is not None:
        return None

    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    if not (backend_dir / "main.py").exists():
        return None

    py_exec = sys.executable
    for candidate in (
        backend_dir / ".venv" / "Scripts" / "python.exe",
        backend_dir / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            py_exec = str(candidate)
            break

    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        for secret_key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "KAGGLE_USERNAME", "KAGGLE_KEY", "ADK_MODEL"):
            if secret_key in st.secrets and str(st.secrets[secret_key]).strip():
                env[secret_key] = str(st.secrets[secret_key]).strip()
    except Exception:
        pass

    proc = subprocess.Popen(
        [py_exec, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(backend_dir),
        env=env,
    )
    for _ in range(30):
        if proc.poll() is not None:
            break
        if check_backend_health(base_url) is not None:
            break
        time.sleep(0.5)
    return proc


def upload_csv_to_backend(base_url: str, uploaded_file: Any, max_rows: int) -> dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
        r = client.post(f"{base_url}/api/upload", params={"max_rows": max_rows}, files=files)
        r.raise_for_status()
        return r.json()


def fetch_session_sample(base_url: str, session_id: str) -> list[dict[str, Any]]:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{base_url}/api/sessions/{session_id}/sample", params={"limit": 50})
            if r.status_code == 200:
                return r.json().get("rows", [])
    except Exception:
        pass
    return []


def fetch_report_pdf_bytes(base_url: str, dashboard: dict[str, Any]) -> bytes | None:
    try:
        with httpx.Client(timeout=30.0) as client:
            r = client.post(f"{base_url}/api/report/pdf", json=dashboard)
            if r.status_code == 200:
                return r.content
    except Exception:
        pass
    return None


def stream_analyze(
    base_url: str,
    prompt: str,
    session_id: str | None,
    max_rows: int,
    use_llm: bool,
    status_placeholders: dict[str, Any],
) -> dict[str, Any] | None:
    payload = {
        "prompt": prompt,
        "session_id": session_id,
        "max_rows": max_rows,
        "use_llm": use_llm,
    }
    final_dashboard: dict[str, Any] | None = None

    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", f"{base_url}/api/analyze/stream", json=payload) as resp:
            resp.raise_for_status()
            current_event = "message"
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    raw_data = line.split(":", 1)[1].strip()
                    evt = json.loads(raw_data)
                    stage = evt.get("stage")
                    msg = evt.get("message", "")
                    if current_event == "agent_started" and stage in status_placeholders:
                        labels = {
                            "agent_1": "Acquiring dataset...",
                            "agent_2": "Cleaning & profiling metrics...",
                            "agent_3": "Generating charts & report...",
                        }
                        status_placeholders[stage].info(f"⏳ {labels.get(stage, msg)}")
                    elif current_event == "agent_completed" and stage in status_placeholders:
                        done_labels = {
                            "agent_1": "Dataset acquired",
                            "agent_2": "Analysis complete",
                            "agent_3": "Dashboard & report ready",
                        }
                        status_placeholders[stage].success(f"✅ {done_labels.get(stage, msg)}")
                    elif current_event == "warning":
                        st.warning(msg)
                    elif current_event == "pipeline_completed":
                        final_dashboard = evt.get("dashboard")
    return final_dashboard


def render_chart(chart: dict[str, Any]) -> None:
    ctype = chart["type"]
    x_key = chart["x_key"]
    y_keys = chart["y_keys"]
    data = chart.get("data", [])
    df = pd.DataFrame(data)

    st.subheader(chart["title"])
    st.caption(f"Chart type: `{ctype}` — {chart.get('rationale', '')}")

    if df.empty:
        st.info("No data points available for this chart.")
        return

    if ctype == "line":
        fig = px.line(
            df,
            x=x_key,
            y=y_keys,
            labels={x_key: chart.get("x_label", x_key), "value": chart.get("y_label", "")},
            markers=len(df) <= 35,
            color_discrete_sequence=THEME_PALETTE,
        )
    elif ctype == "area":
        fig = px.area(
            df,
            x=x_key,
            y=y_keys,
            labels={x_key: chart.get("x_label", x_key), "value": chart.get("y_label", "")},
            color_discrete_sequence=THEME_PALETTE,
        )
    elif ctype in {"bar", "histogram"}:
        fig = px.bar(
            df,
            x=x_key,
            y=y_keys[0],
            labels={x_key: chart.get("x_label", x_key), y_keys[0]: chart.get("y_label", y_keys[0])},
            color_discrete_sequence=["#10B981" if ctype == "bar" else "#38BDF8"],
        )
    elif ctype == "pie":
        fig = px.pie(
            df,
            names=x_key,
            values=y_keys[0],
            hole=0.42,
            color_discrete_sequence=THEME_PALETTE,
        )
    elif ctype == "scatter":
        fig = px.scatter(
            df,
            x=x_key,
            y=y_keys[0],
            labels={x_key: chart.get("x_label", x_key), y_keys[0]: chart.get("y_label", y_keys[0])},
            color_discrete_sequence=["#F59E0B"],
        )
    else:
        fig = go.Figure()

    fig.update_layout(
        paper_bgcolor="rgba(17, 22, 34, 0.78)",
        plot_bgcolor="rgba(9, 13, 22, 0.65)",
        font=dict(color="#E5E7EB"),
        margin=dict(l=20, r=20, t=25, b=30),
        height=360,
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.08)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.08)")
    st.plotly_chart(fig, use_container_width=True)


init_state()

st.markdown('<div class="brand-kicker">⚡ Analytix</div>', unsafe_allow_html=True)
st.markdown('<h1 class="main-hero-title">Multi-Agent Data Analysis</h1>', unsafe_allow_html=True)
st.caption("Autonomous Data Acquisition • Statistical Profiling • Executive Dashboards & PDF Reports")

with st.sidebar:
    st.header("⚙️ Workspace Settings")
    max_rows = st.slider(
        "Max sample rows",
        min_value=50,
        max_value=1000,
        value=500,
        step=50,
        help="Upper limit on rows loaded per analysis so queries stay fast.",
    )

    with st.expander("🔌 Connections & Advanced", expanded=False):
        backend_url = st.text_input("API Endpoint", value=DEFAULT_BACKEND_URL).rstrip("/")
        ensure_local_backend(backend_url)
        health = check_backend_health(backend_url)
        use_llm = st.checkbox(
            "AI Synthesis Enabled",
            value=bool(health and health.get("has_llm_credentials")),
        )
    if health:
        st.success("● Live Engine Online")
        if health.get("has_kaggle_credentials"):
            st.success("● Kaggle Connected")
    else:
        st.error("Analysis engine unreachable.")

    st.divider()
    st.subheader("📁 Upload Custom CSV")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None and st.button("Use Uploaded CSV", use_container_width=True):
        try:
            up_res = upload_csv_to_backend(backend_url, uploaded_file, max_rows)
            st.session_state["uploaded_session"] = up_res
            st.success(f"Loaded '{up_res['filename']}'")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    if st.session_state["uploaded_session"]:
        up = st.session_state["uploaded_session"]
        st.info(f"Active dataset: `{up['filename']}`")
        if st.button("Clear Uploaded CSV"):
            st.session_state["uploaded_session"] = None

with st.form("analyze_form"):
    prompt_col, btn_col = st.columns([5, 1])
    with prompt_col:
        prompt_text = st.text_input(
            "What would you like to analyze?",
            key="prompt_input",
            placeholder="...",
        )
    with btn_col:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Analyze", type="primary", use_container_width=True)

if submitted or st.session_state.get("trigger_run"):
    st.session_state["trigger_run"] = False
    if not st.session_state["prompt_input"].strip():
        st.warning("Please enter an analysis question.")
    elif not health:
        st.error("Cannot run analysis: backend service is offline.")
    else:
        p_cols = st.columns(3)
        placeholders = {
            "agent_1": p_cols[0].empty(),
            "agent_2": p_cols[1].empty(),
            "agent_3": p_cols[2].empty(),
        }
        placeholders["agent_1"].info("1. Data Acquisition")
        placeholders["agent_2"].info("2. Statistical Profiling")
        placeholders["agent_3"].info("3. Visualizations & Report")

        active_sid = (
            st.session_state["uploaded_session"]["session_id"]
            if st.session_state.get("uploaded_session")
            else None
        )
        try:
            dashboard = stream_analyze(
                base_url=backend_url,
                prompt=st.session_state["prompt_input"],
                session_id=active_sid,
                max_rows=max_rows,
                use_llm=use_llm,
                status_placeholders=placeholders,
            )
            if dashboard:
                st.session_state["dashboard"] = dashboard
                st.session_state["sample_rows"] = fetch_session_sample(backend_url, dashboard["session_id"])
                st.session_state["report_pdf_bytes"] = fetch_report_pdf_bytes(backend_url, dashboard)
        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")

dashboard = st.session_state.get("dashboard")
if dashboard:
    st.divider()
    title_col, dl_col = st.columns([4, 1.3])
    with title_col:
        st.header(dashboard["title"])
    with dl_col:
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
        pdf_bytes = st.session_state.get("report_pdf_bytes")
        if pdf_bytes is None:
            pdf_bytes = fetch_report_pdf_bytes(backend_url, dashboard)
            st.session_state["report_pdf_bytes"] = pdf_bytes
        if pdf_bytes:
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"analytix_report_{dashboard.get('session_id', 'analysis')}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        else:
            st.warning("PDF unavailable (check backend).")
    st.write(dashboard["executive_summary"])

    si = dashboard.get("sample_info") or {}
    origin = si.get("data_origin", "unknown")
    origin_labels = {
        "live_kaggle": "Kaggle Dataset",
        "live_yfinance": "Yahoo Finance",
        "live_world_bank": "World Bank Open Data",
        "uploaded_csv": "Uploaded CSV",
        "offline_fallback": "Reference Dataset",
        "demo_sample": "Sample Dataset",
    }
    origin_label = origin_labels.get(origin, "Live Dataset")
    source_desc = dashboard.get("source_description", "")
    if source_desc:
        st.caption(f"Source: **{origin_label}** — {source_desc}")
    else:
        st.caption(f"Source: **{origin_label}**")

    # KPI Row
    kpis = dashboard.get("kpis", [])
    if kpis:
        st.subheader("📌 Key Metrics")
        kpi_cols = st.columns(len(kpis))
        for col, kpi in zip(kpi_cols, kpis):
            with col:
                st.metric(
                    label=kpi["label"],
                    value=kpi["value"],
                    delta=kpi.get("delta"),
                    help=kpi.get("description") or None,
                )

    # Dynamic Chart Grid (2 columns)
    charts = dashboard.get("charts", [])
    if charts:
        st.subheader("📈 Visualizations")
        for i in range(0, len(charts), 2):
            row_cols = st.columns(2)
            for j in range(2):
                if i + j < len(charts):
                    with row_cols[j]:
                        render_chart(charts[i + j])

    # Analysis Report (Findings & Recommendations)
    findings = dashboard.get("key_findings") or []
    recommendations = dashboard.get("recommendations") or []
    if findings or recommendations:
        st.subheader("📝 Analysis Report")
        rep_col1, rep_col2 = st.columns(2)
        with rep_col1:
            st.markdown("**Key Findings**")
            if findings:
                for f_item in findings:
                    st.markdown(f"- {f_item}")
            else:
                st.caption("No key findings generated.")
        with rep_col2:
            st.markdown("**Recommendations**")
            if recommendations:
                for r_item in recommendations:
                    st.markdown(f"- {r_item}")
            else:
                st.caption("No recommendations generated.")

    # Underlying Data Preview
    sample_rows = st.session_state.get("sample_rows")
    if sample_rows:
        with st.expander("🔍 View Underlying Data"):
            st.dataframe(pd.DataFrame(sample_rows), use_container_width=True)

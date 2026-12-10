from __future__ import annotations

import io
import json
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

from agents.pipeline import run_analysis_pipeline, stream_analysis_pipeline
from config import DATA_SESSIONS_DIR, settings
from schemas import AnalyzeRequest, DashboardSpec, UploadResponse
from utils.pdf_export import build_dashboard_pdf_bytes


app = FastAPI(
    title="Multi-Agent Data Analysis API",
    version="0.1.0",
    description="3-Agent Google ADK pipeline (Data Acquisition -> Data Analyst -> Visualization Architect).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "has_llm_credentials": settings.has_llm_credentials(),
        "has_kaggle_credentials": settings.has_kaggle_credentials(),
        "adk_model": settings.adk_model,
        "default_sample_rows": settings.default_sample_rows,
        "max_sample_rows": settings.max_sample_rows,
    }


@app.post("/api/analyze", response_model=DashboardSpec)
async def analyze(request: AnalyzeRequest) -> DashboardSpec:
    return await run_analysis_pipeline(
        prompt=request.prompt,
        session_id=request.session_id,
        max_rows=request.max_rows,
        use_llm=request.use_llm,
    )


@app.post("/api/analyze/stream")
async def analyze_stream(request: AnalyzeRequest) -> StreamingResponse:
    async def event_generator():
        async for evt in stream_analysis_pipeline(
            prompt=request.prompt,
            session_id=request.session_id,
            max_rows=request.max_rows,
            use_llm=request.use_llm,
        ):
            event_name = evt.get("event", "message")
            payload = json.dumps(evt)
            yield f"event: {event_name}\ndata: {payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/upload", response_model=UploadResponse)
async def upload_csv(
    file: UploadFile = File(...),
    max_rows: int = Query(default=500, ge=20, le=2000),
) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    raw_bytes = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_mb} MB limit.",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")

    total_rows = len(df)
    capped_rows = min(max_rows, settings.max_sample_rows)
    sampled = False
    if total_rows > capped_rows:
        df = df.head(capped_rows)
        sampled = True

    session_id = uuid.uuid4().hex[:12]
    session_dir = DATA_SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(session_dir / "raw.csv", index=False)

    sample_note = (
        f"Uploaded '{file.filename}': kept {len(df)} sample rows out of {total_rows} total."
        if sampled
        else f"Uploaded '{file.filename}': {len(df)} rows loaded."
    )
    return UploadResponse(
        session_id=session_id,
        filename=file.filename,
        rows_loaded=len(df),
        total_rows_in_file=total_rows,
        sampled=sampled,
        columns=[str(c) for c in df.columns],
        sample_note=sample_note,
    )


@app.get("/api/sessions/{session_id}/sample")
def get_session_sample(session_id: str, limit: int = Query(default=50, ge=1, le=200)) -> dict:
    raw_path = Path(DATA_SESSIONS_DIR) / session_id / "raw.csv"
    if not raw_path.exists():
        raise HTTPException(status_code=404, detail="Session sample not found.")
    df = pd.read_csv(raw_path).head(limit)
    return {
        "session_id": session_id,
        "columns": [str(c) for c in df.columns],
        "rows": df.fillna("").to_dict(orient="records"),
    }


@app.post("/api/report/pdf")
def generate_report_pdf(spec: DashboardSpec) -> Response:
    pdf_bytes = build_dashboard_pdf_bytes(spec)
    filename = f"analytix_report_{spec.session_id or 'analysis'}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

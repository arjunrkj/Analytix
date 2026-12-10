from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import main as backend_main
from tools import data_fetcher


def test_health_and_csv_upload_and_analyze(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(backend_main, "DATA_SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(data_fetcher, "DATA_SESSIONS_DIR", tmp_path)

    client = TestClient(backend_main.app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Upload a 30-row CSV with max_rows=20 cap to verify bounded sampling on upload
    csv_lines = ["Date,Department,Spend_USD"] + [
        f"2024-01-{(i % 28) + 1:02d},Dept_{i % 4},{100 + i * 10}" for i in range(30)
    ]
    csv_bytes = "\n".join(csv_lines).encode("utf-8")

    up = client.post(
        "/api/upload?max_rows=20",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["rows_loaded"] == 20
    assert up_data["total_rows_in_file"] == 30
    assert up_data["sampled"] is True

    sid = up_data["session_id"]
    an = client.post(
        "/api/analyze",
        json={"prompt": "Summarize department spend", "session_id": sid, "max_rows": 20, "use_llm": False},
    )
    assert an.status_code == 200
    dash = an.json()
    assert dash["session_id"] == sid
    assert len(dash["charts"]) >= 1
    assert len(dash["kpis"]) >= 1

    sample = client.get(f"/api/sessions/{sid}/sample?limit=5")
    assert sample.status_code == 200
    assert len(sample.json()["rows"]) == 5

    # Verify SSE streaming endpoint emits all 3 agent stages and pipeline_completed
    with client.stream(
        "POST",
        "/api/analyze/stream",
        json={"prompt": "Summarize department spend", "session_id": sid, "max_rows": 20, "use_llm": False},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: agent_started" in body
    assert "event: agent_completed" in body
    assert "event: pipeline_completed" in body

    # Verify PDF report export endpoint returns valid PDF bytes
    pdf_resp = client.post("/api/report/pdf", json=dash)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"].startswith("application/pdf")
    assert pdf_resp.content.startswith(b"%PDF-")


from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.dashboard_architect_agent import build_deterministic_dashboard_spec
from agents.data_analyst_agent import run_data_analyst_step
from agents.data_fetcher_agent import run_data_fetcher_step
from agents.pipeline import create_root_pipeline, run_analysis_pipeline
from tools import data_fetcher


def _mock_nvda_df(rows: int = 250) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=rows)
    close = 90.0 * np.exp(np.cumsum(rng.normal(0.0015, 0.025, size=rows)))
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close * 0.99,
            "High": close * 1.02,
            "Low": close * 0.98,
            "Close": close,
            "Volume": rng.integers(30_000_000, 80_000_000, size=rows),
        }
    )


def test_adk_sequential_pipeline_structure() -> None:
    root = create_root_pipeline()
    names = [a.name for a in root.sub_agents]
    assert names == [
        "data_fetcher_agent",
        "data_analyst_agent",
        "dashboard_architect_agent",
    ]


def test_end_to_end_session_state_handoff_stock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(data_fetcher, "DATA_SESSIONS_DIR", tmp_path)

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, period: str = "2y", interval: str = "1d", auto_adjust: bool = True) -> pd.DataFrame:
            df = _mock_nvda_df(180).set_index("Date")
            return df

    monkeypatch.setattr(data_fetcher.yf, "Ticker", _FakeTicker)

    state: dict = {"session_id": "test_nvda", "max_rows": 120}

    # Agent 1
    res1 = run_data_fetcher_step("last 2 years nvidia share analysis", state)
    assert Path(res1["dataset_path"]).exists()
    assert state["dataset_path"] == res1["dataset_path"]
    assert state["sample_info"]["rows_loaded"] == 120  # Enforced sample cap!
    assert state["sample_info"]["sampled"] is True
    assert state["prompt_quality"]["detected_domain"] == "stock"
    assert len(state["prompt_quality"]["alternate_prompts"]) >= 2

    # Agent 2
    res2 = run_data_analyst_step(state)
    assert res2["row_count"] == 120
    assert "analysis_payload" in state
    assert "time_series" in state["analysis_payload"]["chart_candidates"]
    assert "histogram" in state["analysis_payload"]["chart_candidates"]

    # Agent 3
    spec = build_deterministic_dashboard_spec(state)
    assert spec.session_id == "test_nvda"
    assert len(spec.kpis) >= 3
    assert 2 <= len(spec.charts) <= 4
    chart_types = {c.type for c in spec.charts}
    assert "histogram" in chart_types
    assert "area" in chart_types or "line" in chart_types


def test_ethiopia_child_birth_and_alternate_prompts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(data_fetcher, "DATA_SESSIONS_DIR", tmp_path)

    # Simulate offline World Bank fallback cleanly
    class _FailingClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url: str):
            raise RuntimeError("Offline test mode")

    monkeypatch.setattr(data_fetcher.httpx, "Client", _FailingClient)

    spec = asyncio.run(
        run_analysis_pipeline(
            prompt="ethiopia child birth analysis",
            session_id="test_eth",
            max_rows=500,
            use_llm=False,
        )
    )
    assert spec.prompt_quality is not None
    assert spec.prompt_quality.detected_domain == "demographics_health"
    assert len(spec.prompt_quality.alternate_prompts) >= 3
    assert spec.sample_info is not None
    assert spec.sample_info.rows_loaded <= 500
    assert any("Birth" in k.label or "Fertility" in k.label for k in spec.kpis)


def test_ambiguous_prompt_suggests_alternates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(data_fetcher, "DATA_SESSIONS_DIR", tmp_path)
    spec = asyncio.run(
        run_analysis_pipeline(
            prompt="analyze data",
            session_id="test_vague",
            max_rows=100,
            use_llm=False,
        )
    )
    assert spec.prompt_quality is not None
    assert spec.prompt_quality.quality == "ambiguous"
    assert len(spec.prompt_quality.alternate_prompts) >= 3
    assert spec.sample_info is not None
    assert spec.sample_info.rows_loaded <= 100


def test_kaggle_bounded_sample_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(data_fetcher, "DATA_SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(data_fetcher.settings, "kaggle_key", "KGAT_test_key")
    monkeypatch.setattr(data_fetcher.settings, "kaggle_username", "test_user")

    csv_payload = b"PassengerId,Survived,Pclass,Age,Fare\n" + b"\n".join(
        f"{i},{i % 2},{(i % 3) + 1},{20 + i},{10.5 + i}".encode("utf-8") for i in range(1, 50)
    )

    class _FakeStreamResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size: int = 65536):
            yield csv_payload

    class _FakeResp:
        def __init__(self, status_code: int, payload):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("HTTP error")

        def json(self):
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def get(self, url: str, params=None, headers=None):
            if url.endswith("/datasets/list"):
                return _FakeResp(200, [{"ref": "demo/titanic", "title": "Titanic Dataset", "totalBytes": len(csv_payload)}])
            if "/datasets/list/demo/titanic" in url:
                return _FakeResp(200, {"datasetFiles": [{"name": "train.csv", "totalBytes": len(csv_payload)}]})
            return _FakeResp(404, {})

        def stream(self, method: str, url: str, headers=None):
            return _FakeStreamResp()

    monkeypatch.setattr(data_fetcher.httpx, "Client", _FakeClient)

    spec = asyncio.run(
        run_analysis_pipeline(
            prompt="Titanic passenger survival analysis",
            session_id="test_kaggle",
            max_rows=25,
            use_llm=False,
        )
    )
    assert spec.sample_info is not None
    assert spec.sample_info.data_origin == "live_kaggle"
    assert spec.sample_info.rows_loaded == 25  # Enforced max_rows cap!
    assert "demo/titanic" in spec.source_description
    assert len(spec.charts) >= 1

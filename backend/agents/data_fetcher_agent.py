from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext

from config import settings
from tools.data_fetcher import (
    assess_prompt_quality,
    fetch_kaggle_dataset_sample,
    fetch_stock_data,
    fetch_world_bank_sample,
    load_built_in_sample,
    load_session_csv,
    resolve_country_and_indicators,
    resolve_stock_ticker,
    search_kaggle_datasets,
    search_stock_ticker,
)


def assess_prompt_tool(query: str, tool_context: ToolContext) -> dict[str, Any]:
    """Assess prompt clarity and generate alternate prompt ideas for the user."""
    has_csv = bool(tool_context.state.get("has_uploaded_csv", False))
    return assess_prompt_quality(query=query, has_uploaded_csv=has_csv, tool_context=tool_context)


def fetch_stock_sample_tool(ticker: str, period: str = "2y", tool_context: ToolContext = None) -> dict[str, Any]:
    """Fetch a bounded sample of daily stock OHLCV data (<= max_rows) and store metadata in session.state."""
    max_rows = int(tool_context.state.get("max_rows", settings.default_sample_rows)) if tool_context else settings.default_sample_rows
    sid = tool_context.state.get("session_id") if tool_context else None
    return fetch_stock_data(ticker=ticker, period=period, max_rows=max_rows, session_id=sid, tool_context=tool_context)


def fetch_world_bank_sample_tool(
    country_code: str,
    country_name: str,
    topic_key: str = "child_birth",
    tool_context: ToolContext = None,
) -> dict[str, Any]:
    """Fetch a compact multi-indicator World Bank annual sample (e.g., child_birth, population, health, economy)."""
    max_rows = int(tool_context.state.get("max_rows", settings.default_sample_rows)) if tool_context else settings.default_sample_rows
    sid = tool_context.state.get("session_id") if tool_context else None
    return fetch_world_bank_sample(
        country_code=country_code,
        country_name=country_name,
        topic_key=topic_key,
        max_rows=max_rows,
        session_id=sid,
        tool_context=tool_context,
    )


def load_uploaded_csv_tool(tool_context: ToolContext) -> dict[str, Any]:
    """Load and validate an already-uploaded CSV for the current session."""
    sid = str(tool_context.state.get("session_id", ""))
    max_rows = int(tool_context.state.get("max_rows", settings.default_sample_rows))
    return load_session_csv(session_id=sid, max_rows=max_rows, tool_context=tool_context)


def load_demo_sample_tool(tool_context: ToolContext) -> dict[str, Any]:
    """Load a compact built-in sample CSV ONLY when the prompt is completely generic (e.g. 'analyze data')."""
    sid = tool_context.state.get("session_id")
    max_rows = int(tool_context.state.get("max_rows", settings.default_sample_rows))
    return load_built_in_sample(max_rows=max_rows, session_id=sid, tool_context=tool_context)


def search_stock_ticker_tool(query: str, tool_context: ToolContext) -> dict[str, Any]:
    """Resolve any company, crypto, or index name to its Yahoo Finance ticker symbol."""
    return search_stock_ticker(query=query)


def search_kaggle_datasets_tool(query: str, tool_context: ToolContext) -> list[dict[str, Any]]:
    """Search Kaggle for small CSV datasets matching a topic query."""
    return search_kaggle_datasets(query=query)


def fetch_kaggle_sample_tool(query: str, dataset_ref: str = "", tool_context: ToolContext = None) -> dict[str, Any]:
    """Search Kaggle (or use owner/slug dataset_ref) and download a bounded CSV sample (<= 5 MB, <= max_rows)."""
    sid = tool_context.state.get("session_id") if tool_context else None
    max_rows = int(tool_context.state.get("max_rows", settings.default_sample_rows)) if tool_context else settings.default_sample_rows
    return fetch_kaggle_dataset_sample(
        query=query,
        dataset_ref=dataset_ref,
        max_rows=max_rows,
        session_id=sid,
        tool_context=tool_context,
    )


def create_data_fetcher_agent(model_name: str | None = None) -> LlmAgent:
    return LlmAgent(
        name="data_fetcher_agent",
        model=model_name or settings.adk_model,
        description="Parses user prompt, evaluates prompt specificity with alternate prompt ideas, and fetches bounded sample data from Kaggle, yfinance, World Bank, or uploaded CSV.",
        instruction=(
            "You are Agent 1 (Data Acquisition Agent). Your job is to:\n"
            "1. ALWAYS call `assess_prompt_tool` first with the user's query so `session.state['prompt_quality']` contains quality feedback and alternate prompt ideas.\n"
            "2. Check if `has_uploaded_csv` is True in session state. If True, call `load_uploaded_csv_tool`.\n"
            "3. Otherwise, acquire a real bounded sample dataset for the user's prompt:\n"
            "   - For stocks, shares, ETFs, or crypto (e.g. NVDA, Nvidia, AAPL, Tesla, Bitcoin), call `search_stock_ticker_tool` if you need the exact ticker, then call `fetch_stock_sample_tool` with the ticker and period (default '2y').\n"
            "   - For country-level macro, demographic, child birth, fertility, mortality, population, GDP, education, or climate indicators (e.g. Ethiopia child birth), call `fetch_world_bank_sample_tool` (unless the user explicitly asks for Kaggle) with ISO3 code (e.g. 'ETH'), country_name (e.g. 'Ethiopia'), and topic_key ('child_birth', 'population', 'health', 'economy', 'inflation_unemployment', 'education', or 'climate_energy').\n"
            "   - For ANY other dataset topic (e.g. Titanic, housing prices, Netflix, coffee sales, heart disease, IPL, EV sales, air quality, or any explicit Kaggle request), call `fetch_kaggle_sample_tool` with a concise topic `query` (or `search_kaggle_datasets_tool` first to pick the best small CSV `dataset_ref`).\n"
            "   - ONLY call `load_demo_sample_tool` if the prompt has zero topic (e.g. literally 'analyze data' or 'demo') OR if Kaggle/stock/World Bank lookups all fail.\n"
            "4. Never dump raw CSV rows in your response. Summarize only the dataset_path, source_description, row count, sample note, and alternate prompt ideas."
        ),
        tools=[
            assess_prompt_tool,
            load_uploaded_csv_tool,
            search_kaggle_datasets_tool,
            fetch_kaggle_sample_tool,
            search_stock_ticker_tool,
            fetch_stock_sample_tool,
            fetch_world_bank_sample_tool,
            load_demo_sample_tool,
        ],
    )


def run_data_fetcher_step(prompt: str, state: dict[str, Any]) -> dict[str, Any]:
    """Deterministic equivalent of Agent 1 using the exact same underlying tools and session.state keys."""

    class _StateCtx:
        def __init__(self, backing: dict[str, Any]) -> None:
            self.state = backing

    ctx = _StateCtx(state)
    has_csv = bool(state.get("has_uploaded_csv", False))
    sid = state.get("session_id")
    max_rows = int(state.get("max_rows", settings.default_sample_rows))
    q_lower = prompt.lower().strip()

    assess_prompt_quality(query=prompt, has_uploaded_csv=has_csv, tool_context=ctx)

    if has_csv and sid:
        return load_session_csv(session_id=str(sid), max_rows=max_rows, tool_context=ctx)

    if "kaggle" not in q_lower:
        ticker, period = resolve_stock_ticker(prompt)
        if not ticker and any(w in q_lower for w in ["stock", "share", "shares", "ticker", "etf", "crypto"]):
            found = search_stock_ticker(prompt)
            ticker = found.get("ticker")
            period = found.get("period", period)
        if ticker:
            return fetch_stock_data(ticker=ticker, period=period, max_rows=max_rows, session_id=sid, tool_context=ctx)

        iso3, country_name, topic_key, _ = resolve_country_and_indicators(prompt)
        if iso3 or any(w in q_lower for w in ["birth", "fertility", "mortality", "population", "gdp", "life expectancy", "inflation", "literacy", "co2"]):
            return fetch_world_bank_sample(
                country_code=iso3 or "WLD",
                country_name=country_name,
                topic_key=topic_key,
                max_rows=max_rows,
                session_id=sid,
                tool_context=ctx,
            )

    generic_phrases = {"analyze data", "analyze", "data", "test", "demo", "sample", "show me a chart", "hello"}
    if q_lower not in generic_phrases and settings.has_kaggle_credentials():
        try:
            return fetch_kaggle_dataset_sample(
                query=prompt,
                max_rows=max_rows,
                session_id=sid,
                tool_context=ctx,
            )
        except Exception:
            pass

    return load_built_in_sample(max_rows=max_rows, session_id=sid, tool_context=ctx)

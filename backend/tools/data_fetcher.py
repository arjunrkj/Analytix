from __future__ import annotations

import io
import json
import re
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from config import DATA_SESSIONS_DIR, settings
from schemas import PromptQualityReport, PromptSuggestion, SampleInfo


# Common company name -> ticker mapping for friendly natural-language queries
COMPANY_TO_TICKER: dict[str, str] = {
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "msft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "googl": "GOOGL",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "meta": "META",
    "facebook": "META",
    "amd": "AMD",
    "intel": "INTC",
    "netflix": "NFLX",
    "reliance": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY",
    "spy": "SPY",
    "s&p": "SPY",
    "qqq": "QQQ",
    "nasdaq": "QQQ",
}

COUNTRY_TO_ISO3: dict[str, tuple[str, str]] = {
    "ethiopia": ("ETH", "Ethiopia"),
    "india": ("IND", "India"),
    "kenya": ("KEN", "Kenya"),
    "nigeria": ("NGA", "Nigeria"),
    "rwanda": ("RWA", "Rwanda"),
    "ghana": ("GHA", "Ghana"),
    "south africa": ("ZAF", "South Africa"),
    "united states": ("USA", "United States"),
    "usa": ("USA", "United States"),
    "us": ("USA", "United States"),
    "china": ("CHN", "China"),
    "brazil": ("BRA", "Brazil"),
    "indonesia": ("IDN", "Indonesia"),
    "bangladesh": ("BGD", "Bangladesh"),
    "pakistan": ("PAK", "Pakistan"),
    "germany": ("DEU", "Germany"),
    "uk": ("GBR", "United Kingdom"),
    "united kingdom": ("GBR", "United Kingdom"),
    "japan": ("JPN", "Japan"),
    "world": ("WLD", "World"),
    "global": ("WLD", "World"),
}

# Curated compact World Bank indicator bundles (each returns <= ~30 rows per indicator)
TOPIC_INDICATOR_BUNDLES: dict[str, list[tuple[str, str]]] = {
    "child_birth": [
        ("SP.DYN.CBRT.IN", "Crude_Birth_Rate_per_1000"),
        ("SP.DYN.TFRT.IN", "Fertility_Rate_Births_per_Woman"),
        ("SH.DYN.MORT", "Under5_Mortality_per_1000"),
        ("SP.DYN.IMRT.IN", "Infant_Mortality_per_1000"),
    ],
    "population": [
        ("SP.POP.TOTL", "Total_Population"),
        ("SP.POP.GROW", "Population_Growth_Pct"),
        ("SP.URB.TOTL.IN.ZS", "Urban_Population_Pct"),
    ],
    "health": [
        ("SP.DYN.LE00.IN", "Life_Expectancy_Years"),
        ("SH.DYN.MORT", "Under5_Mortality_per_1000"),
        ("SH.XPD.CHEX.PC.CD", "Health_Expenditure_Per_Capita_USD"),
    ],
    "economy": [
        ("NY.GDP.MKTP.CD", "GDP_Current_USD"),
        ("NY.GDP.PCAP.CD", "GDP_Per_Capita_USD"),
        ("NY.GDP.MKTP.KD.ZG", "GDP_Growth_Annual_Pct"),
    ],
    "inflation_unemployment": [
        ("FP.CPI.TOTL.ZG", "Inflation_CPI_Annual_Pct"),
        ("SL.UEM.TOTL.ZS", "Unemployment_Rate_Pct"),
        ("NY.GDP.MKTP.KD.ZG", "GDP_Growth_Annual_Pct"),
    ],
    "education": [
        ("SE.ADT.LITR.ZS", "Adult_Literacy_Rate_Pct"),
        ("SE.PRM.ENRR", "Primary_School_Enrollment_Pct"),
        ("SE.SEC.ENRR", "Secondary_School_Enrollment_Pct"),
    ],
    "climate_energy": [
        ("EN.ATM.CO2E.PC", "CO2_Emissions_Metric_Tons_Per_Capita"),
        ("EG.FEC.RNEW.ZS", "Renewable_Energy_Share_Pct"),
        ("EG.USE.ELEC.KH.PC", "Electric_Power_Consumption_kWh_Per_Capita"),
    ],
}

# Compact offline fallback dataset for Ethiopia child birth & mortality (World Bank public figures)
ETHIOPIA_FALLBACK_SERIES: list[dict[str, Any]] = [
    {"Year": 2000, "Crude_Birth_Rate_per_1000": 41.3, "Fertility_Rate_Births_per_Woman": 6.53, "Under5_Mortality_per_1000": 141.4, "Infant_Mortality_per_1000": 87.3},
    {"Year": 2002, "Crude_Birth_Rate_per_1000": 40.1, "Fertility_Rate_Births_per_Woman": 6.23, "Under5_Mortality_per_1000": 127.6, "Infant_Mortality_per_1000": 80.1},
    {"Year": 2004, "Crude_Birth_Rate_per_1000": 38.7, "Fertility_Rate_Births_per_Woman": 5.91, "Under5_Mortality_per_1000": 114.2, "Infant_Mortality_per_1000": 73.0},
    {"Year": 2006, "Crude_Birth_Rate_per_1000": 37.3, "Fertility_Rate_Births_per_Woman": 5.58, "Under5_Mortality_per_1000": 101.6, "Infant_Mortality_per_1000": 66.0},
    {"Year": 2008, "Crude_Birth_Rate_per_1000": 35.8, "Fertility_Rate_Births_per_Woman": 5.24, "Under5_Mortality_per_1000": 89.8, "Infant_Mortality_per_1000": 59.3},
    {"Year": 2010, "Crude_Birth_Rate_per_1000": 34.4, "Fertility_Rate_Births_per_Woman": 4.92, "Under5_Mortality_per_1000": 79.0, "Infant_Mortality_per_1000": 53.0},
    {"Year": 2012, "Crude_Birth_Rate_per_1000": 33.4, "Fertility_Rate_Births_per_Woman": 4.66, "Under5_Mortality_per_1000": 69.8, "Infant_Mortality_per_1000": 47.4},
    {"Year": 2014, "Crude_Birth_Rate_per_1000": 32.8, "Fertility_Rate_Births_per_Woman": 4.49, "Under5_Mortality_per_1000": 62.3, "Infant_Mortality_per_1000": 42.9},
    {"Year": 2016, "Crude_Birth_Rate_per_1000": 32.3, "Fertility_Rate_Births_per_Woman": 4.37, "Under5_Mortality_per_1000": 56.2, "Infant_Mortality_per_1000": 39.2},
    {"Year": 2018, "Crude_Birth_Rate_per_1000": 31.8, "Fertility_Rate_Births_per_Woman": 4.25, "Under5_Mortality_per_1000": 51.3, "Infant_Mortality_per_1000": 36.1},
    {"Year": 2020, "Crude_Birth_Rate_per_1000": 31.1, "Fertility_Rate_Births_per_Woman": 4.13, "Under5_Mortality_per_1000": 47.3, "Infant_Mortality_per_1000": 33.6},
    {"Year": 2022, "Crude_Birth_Rate_per_1000": 30.3, "Fertility_Rate_Births_per_Woman": 3.99, "Under5_Mortality_per_1000": 43.9, "Infant_Mortality_per_1000": 31.4},
]


def _get_session_id(tool_context: Any | None, explicit_session_id: str | None = None) -> str:
    if explicit_session_id:
        return explicit_session_id
    if tool_context is not None and hasattr(tool_context, "state"):
        sid = tool_context.state.get("session_id")
        if sid:
            return str(sid)
    return uuid.uuid4().hex[:12]


def _session_dir(session_id: str) -> Path:
    d = DATA_SESSIONS_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _set_state(tool_context: Any | None, updates: dict[str, Any]) -> None:
    if tool_context is not None and hasattr(tool_context, "state"):
        for k, v in updates.items():
            tool_context.state[k] = v


def _build_schema_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        summary.append(
            {
                "name": str(col),
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "null_count": int(series.isna().sum()),
                "nunique": int(series.nunique(dropna=True)),
            }
        )
    return summary


def resolve_stock_ticker(query: str) -> tuple[str | None, str]:
    q_lower = query.lower()
    for name, ticker in COMPANY_TO_TICKER.items():
        if re.search(rf"\b{re.escape(name)}\b", q_lower):
            period = _extract_stock_period(q_lower)
            return ticker, period
    # Match explicit uppercase tickers (2-5 chars) in original query, excluding common words
    stop_words = {"LAST", "YEAR", "YEARS", "STOCK", "SHARE", "DATA", "ANALYZE", "ANALYSIS", "CSV", "AND", "THE", "FOR", "WITH", "SHOW"}
    for token in re.findall(r"\b[A-Z]{2,5}(?:\.[A-Z]{1,2})?\b", query):
        if token not in stop_words:
            return token, _extract_stock_period(q_lower)
    return None, _extract_stock_period(q_lower)


def _extract_stock_period(q_lower: str) -> str:
    if re.search(r"\b(6\s*m|6\s*months?|half\s*year)\b", q_lower):
        return "6mo"
    if re.search(r"\b(3\s*m|3\s*months?|quarter)\b", q_lower):
        return "3mo"
    if re.search(r"\b(1\s*y|1\s*year|last\s*year)\b", q_lower):
        return "1y"
    if re.search(r"\b(2\s*y|2\s*years?|two\s*years?)\b", q_lower):
        return "2y"
    if re.search(r"\b(5\s*y|5\s*years?)\b", q_lower):
        return "5y"
    return settings.default_stock_period


def resolve_country_and_indicators(query: str) -> tuple[str | None, str, str, list[tuple[str, str]]]:
    q_lower = query.lower()
    iso3: str | None = None
    country_name = "World"
    for name, (code, label) in COUNTRY_TO_ISO3.items():
        if re.search(rf"\b{re.escape(name)}\b", q_lower):
            iso3 = code
            country_name = label
            break

    topic_key = "child_birth"
    if any(w in q_lower for w in ["birth", "fertility", "child", "infant", "mortality", "maternal", "neonatal"]):
        topic_key = "child_birth"
    elif any(w in q_lower for w in ["population", "urban", "demographic"]):
        topic_key = "population"
    elif any(w in q_lower for w in ["life expectancy", "health", "expenditure"]):
        topic_key = "health"
    elif any(w in q_lower for w in ["inflation", "cpi", "unemployment", "jobs"]):
        topic_key = "inflation_unemployment"
    elif any(w in q_lower for w in ["literacy", "education", "school", "enrollment"]):
        topic_key = "education"
    elif any(w in q_lower for w in ["co2", "emission", "renewable", "climate", "energy"]):
        topic_key = "climate_energy"
    elif any(w in q_lower for w in ["gdp", "economy", "income", "growth"]):
        topic_key = "economy"
    elif iso3 is not None:
        topic_key = "population"

    return iso3, country_name, topic_key, TOPIC_INDICATOR_BUNDLES[topic_key]


def search_stock_ticker(query: str) -> dict[str, Any]:
    """Resolve a company/crypto/index query to a ticker symbol via local map or yfinance.Search."""
    ticker, period = resolve_stock_ticker(query)
    if ticker:
        return {"ticker": ticker, "period": period, "source": "direct_match"}
    try:
        search = yf.Search(query, max_results=5)
        quotes = getattr(search, "quotes", None) or []
        for q in quotes:
            sym = q.get("symbol")
            if sym:
                return {
                    "ticker": sym,
                    "period": period,
                    "shortname": q.get("shortname", ""),
                    "quoteType": q.get("quoteType", ""),
                    "source": "yfinance_search",
                }
    except Exception:
        pass
    return {"ticker": None, "period": period, "source": "not_found"}


def _kaggle_headers() -> dict[str, str]:
    key = settings.resolved_kaggle_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _clean_kaggle_search_terms(query: str) -> str:
    stop = {"analyze", "analysis", "dataset", "datasets", "kaggle", "data", "show", "me", "the", "of", "for", "on", "in", "last", "years", "year", "with", "sample", "csv", "please"}
    tokens = [t for t in re.findall(r"[A-Za-z0-9_-]+", query.lower()) if t not in stop]
    return " ".join(tokens[:6]) or query.strip()


def search_kaggle_datasets(query: str, max_bytes: int | None = None) -> list[dict[str, Any]]:
    """Search Kaggle for small CSV datasets matching a query."""
    if not settings.has_kaggle_credentials():
        return []
    cap_bytes = max_bytes or settings.kaggle_max_bytes
    search_q = _clean_kaggle_search_terms(query)
    headers = _kaggle_headers()
    results: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=10.0) as client:
            for use_size_filter in (True, False):
                params: dict[str, Any] = {
                    "search": search_q,
                    "filetype": "csv",
                    "sortBy": "votes",
                    "page": 1,
                }
                if use_size_filter:
                    params["maxSize"] = cap_bytes
                r = client.get("https://www.kaggle.com/api/v1/datasets/list", params=params, headers=headers)
                r.raise_for_status()
                items = r.json()
                if isinstance(items, list) and items:
                    for it in items[:10]:
                        results.append(
                            {
                                "ref": it.get("ref", ""),
                                "title": it.get("title", ""),
                                "totalBytes": int(it.get("totalBytes") or 0),
                                "downloadCount": int(it.get("downloadCount") or 0),
                                "usabilityRating": it.get("usabilityRating", 0),
                            }
                        )
                    break
    except Exception:
        return []
    return results


def fetch_kaggle_dataset_sample(
    query: str = "",
    dataset_ref: str = "",
    max_rows: int = 500,
    session_id: str | None = None,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Search Kaggle (or use dataset_ref), pick a small CSV file (<= kaggle_max_bytes), and load <= max_rows."""
    if not settings.has_kaggle_credentials():
        raise RuntimeError("Kaggle credentials (KAGGLE_KEY) are not configured.")

    sid = _get_session_id(tool_context, session_id)
    max_rows = max(20, min(int(max_rows), settings.max_sample_rows))
    cap_bytes = settings.kaggle_max_bytes
    headers = _kaggle_headers()

    candidates: list[dict[str, Any]] = []
    if dataset_ref.strip():
        candidates.append({"ref": dataset_ref.strip(), "title": dataset_ref.strip(), "totalBytes": 0})
    else:
        candidates = search_kaggle_datasets(query, max_bytes=cap_bytes)

    if not candidates:
        raise ValueError(f"No Kaggle CSV datasets found matching '{query}'.")

    chosen_ref = ""
    chosen_title = ""
    chosen_file = ""
    chosen_bytes = 0

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for cand in candidates[:5]:
            ref = cand["ref"]
            if "/" not in ref:
                continue
            list_resp = client.get(f"https://www.kaggle.com/api/v1/datasets/list/{ref}", headers=headers)
            if list_resp.status_code != 200:
                continue
            files = list_resp.json().get("datasetFiles", [])
            csv_files = [f for f in files if str(f.get("name", "")).lower().endswith(".csv")]
            if not csv_files:
                continue
            # Prefer CSV files within byte cap; smallest non-empty first for fast experimentation
            small_csvs = [f for f in csv_files if 0 < int(f.get("totalBytes") or 0) <= cap_bytes]
            picked = sorted(small_csvs or csv_files, key=lambda f: int(f.get("totalBytes") or 0))[0]
            chosen_ref = ref
            chosen_title = cand.get("title") or ref
            chosen_file = str(picked["name"])
            chosen_bytes = int(picked.get("totalBytes") or 0)
            break

        if not chosen_ref or not chosen_file:
            raise ValueError(f"No downloadable CSV file found in top Kaggle matches for '{query}'.")

        dl_url = f"https://www.kaggle.com/api/v1/datasets/download/{chosen_ref}/{chosen_file}"
        buf = bytearray()
        truncated_stream = False
        with client.stream("GET", dl_url, headers=headers) as stream_resp:
            stream_resp.raise_for_status()
            for chunk in stream_resp.iter_bytes(chunk_size=65536):
                buf.extend(chunk)
                if len(buf) >= cap_bytes:
                    truncated_stream = True
                    break

    raw_bytes = bytes(buf)
    if raw_bytes[:4] == b"PK\x03\x04":
        if truncated_stream:
            raise ValueError(
                f"Kaggle returned a compressed archive larger than {cap_bytes // (1024 * 1024)} MB limit for '{chosen_file}'."
            )
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found inside downloaded Kaggle archive for {chosen_ref}.")
            target_member = csv_names[0]
            with zf.open(target_member) as member_fp:
                df = pd.read_csv(member_fp, nrows=max_rows, on_bad_lines="skip")
    else:
        if truncated_stream:
            # Trim incomplete trailing line before parsing
            last_nl = raw_bytes.rfind(b"\n")
            if last_nl > 0:
                raw_bytes = raw_bytes[:last_nl]
        df = pd.read_csv(io.BytesIO(raw_bytes), nrows=max_rows, on_bad_lines="skip")

    if df.empty:
        raise ValueError(f"Downloaded Kaggle CSV '{chosen_file}' from '{chosen_ref}' had 0 parseable rows.")

    out_path = _session_dir(sid) / "raw.csv"
    df.to_csv(out_path, index=False)

    sampled = bool(truncated_stream or len(df) >= max_rows)
    size_mb = (chosen_bytes / (1024 * 1024)) if chosen_bytes else (len(raw_bytes) / (1024 * 1024))
    sample_note = (
        f"Downloaded from Kaggle '{chosen_ref}' ({chosen_file}, ~{size_mb:.2f} MB): "
        f"loaded {len(df)} sample rows (capped at {max_rows})."
    )
    source_desc = f"Kaggle: {chosen_title} [{chosen_ref} / {chosen_file}]"

    sample_info = SampleInfo(
        total_rows_available=len(df),
        rows_loaded=len(df),
        sampled=sampled,
        sample_note=sample_note,
        data_origin="live_kaggle",
        dataset_path=str(out_path),
    ).model_dump()
    schema_summary = _build_schema_summary(df)

    _set_state(
        tool_context,
        {
            "session_id": sid,
            "dataset_path": str(out_path),
            "source_description": source_desc,
            "schema_summary": schema_summary,
            "sample_info": sample_info,
            "domain": "kaggle",
        },
    )
    return {
        "session_id": sid,
        "dataset_path": str(out_path),
        "source_description": source_desc,
        "sample_info": sample_info,
        "schema_summary": schema_summary,
    }


def assess_prompt_quality(query: str, has_uploaded_csv: bool = False, tool_context: Any | None = None) -> dict[str, Any]:
    """Evaluate prompt specificity and produce alternate prompt ideas for Agent 1."""
    q = query.strip()
    q_lower = q.lower()
    word_count = len(q.split())

    ticker, period = resolve_stock_ticker(q)
    iso3, country_name, topic_key, _ = resolve_country_and_indicators(q)

    suggestions: list[PromptSuggestion] = []

    if has_uploaded_csv:
        quality = "clear" if word_count >= 4 else "broad"
        feedback = (
            "Analyzing your uploaded CSV sample."
            if quality == "clear"
            else "Your prompt is quite short for a custom CSV. Try specifying target KPIs, date columns, or segments."
        )
        suggestions = [
            PromptSuggestion(
                prompt=f"{q} — highlight top anomalies, outliers, and segment breakdown",
                reason="Adds outlier detection and categorical segmentation on top of the baseline summary.",
                category="deep_dive",
            ),
            PromptSuggestion(
                prompt="Profile all numeric distributions, correlations, and top 5 categories in the uploaded dataset",
                reason="Produces complementary histogram, scatter, and bar/pie views.",
                category="refined",
            ),
            PromptSuggestion(
                prompt="Summarize time-based trends and compute period-over-period growth rates",
                reason="Focuses on temporal movement if a date column exists.",
                category="comparison",
            ),
        ]
        report = PromptQualityReport(
            quality=quality,
            feedback=feedback,
            detected_domain="custom_csv",
            alternate_prompts=suggestions,
        )
    elif ticker is not None:
        has_timeframe = any(w in q_lower for w in ["year", "month", "ytd", "quarter", "2y", "1y", "6m", "day", "week"])
        has_metric = any(w in q_lower for w in ["volatility", "return", "drawdown", "volume", "trend", "risk", "compare"])
        if word_count <= 2 or not (has_timeframe and has_metric):
            quality = "broad" if word_count >= 3 else "ambiguous"
            feedback = (
                f"Detected ticker {ticker} (defaulting to a bounded {period} daily sample). "
                "You can get richer charts by specifying risk/return metrics or adding a peer comparison."
            )
        else:
            quality = "clear"
            feedback = f"Clear stock analysis prompt for {ticker} ({period} sample). Here are complementary follow-up angles:"

        suggestions = [
            PromptSuggestion(
                prompt=f"Analyze {ticker} last {period} daily returns, volatility, and max drawdown",
                reason="Explicitly surfaces risk KPIs alongside the price trend and return histogram.",
                category="refined",
            ),
            PromptSuggestion(
                prompt=f"Last 6 months {ticker} price vs trading volume correlation analysis",
                reason="Uses an even smaller 6-month sample (~125 rows) and highlights price-volume scatter dynamics.",
                category="deep_dive",
            ),
            PromptSuggestion(
                prompt=f"Last 1 year {ticker} closing price trend with monthly return breakdown",
                reason="Focuses on recent 1-year momentum with concise ~250-row download.",
                category="comparison",
            ),
        ]
        report = PromptQualityReport(
            quality=quality,
            feedback=feedback,
            detected_domain="stock",
            alternate_prompts=suggestions,
        )
    elif iso3 is not None or any(w in q_lower for w in ["birth", "fertility", "mortality", "population", "gdp", "life expectancy"]):
        country_label = country_name if iso3 else "World"
        has_years = bool(re.search(r"\b(19|20)\d{2}\b", q_lower)) or "last" in q_lower or "year" in q_lower
        quality = "broad" if (not has_years or word_count <= 5) else "clear"
        feedback = (
            f"Detected {topic_key.replace('_', ' ')} indicator query for {country_label}. "
            "Downloading a compact multi-indicator sample (2000–2024 annual series, ~25 rows). "
            "If you meant specific sub-regions, age cohorts, or cross-country benchmarks, try one of the alternate prompts below."
        )
        if topic_key == "child_birth":
            suggestions = [
                PromptSuggestion(
                    prompt=f"Analyze {country_label} crude birth rate, fertility rate, and under-5 mortality from 2000 to 2023",
                    reason="Combines birth rate with fertility and child survival indicators in one compact table.",
                    category="refined",
                ),
                PromptSuggestion(
                    prompt=f"Compare {country_label} child mortality improvement vs fertility decline over the last 20 years",
                    reason="Highlights correlation (scatter) and long-term demographic transition trends.",
                    category="deep_dive",
                ),
                PromptSuggestion(
                    prompt=f"Analyze {country_label} population growth and urbanization trend (2000–2023)",
                    reason="Connects birth trends with overall population growth and urban shift.",
                    category="comparison",
                ),
            ]
        else:
            suggestions = [
                PromptSuggestion(
                    prompt=f"Analyze {country_label} {topic_key.replace('_', ' ')} indicators from 2005 to 2023",
                    reason="Narrows the window to ~18 recent annual observations for cleaner trend KPIs.",
                    category="refined",
                ),
                PromptSuggestion(
                    prompt=f"Analyze {country_label} child birth and fertility rate trends (2000–2023)",
                    reason="Explores demographic drivers behind population and economic indicators.",
                    category="deep_dive",
                ),
                PromptSuggestion(
                    prompt=f"Analyze {country_label} GDP per capita and economic growth trend (2000–2023)",
                    reason="Adds macroeconomic context with a compact ~24-row World Bank sample.",
                    category="comparison",
                ),
            ]
        report = PromptQualityReport(
            quality=quality,
            feedback=feedback,
            detected_domain="demographics_health",
            alternate_prompts=suggestions,
        )
    else:
        generic_phrases = {"analyze data", "analyze", "data", "test", "demo", "sample", "show me a chart", "hello"}
        is_generic = q_lower in generic_phrases or (word_count <= 2 and "kaggle" not in q_lower)
        if not is_generic and settings.has_kaggle_credentials():
            quality = "clear" if word_count >= 4 else "broad"
            feedback = (
                f"Detected topical dataset query ('{q}'). Searching Kaggle for a small CSV sample "
                f"(<= {settings.kaggle_max_bytes // (1024 * 1024)} MB, capped at {settings.default_sample_rows} rows)."
            )
            suggestions = [
                PromptSuggestion(
                    prompt=f"{q} — top segments, distribution, and key correlations",
                    reason="Guides Agent 3 toward complementary categorical, histogram, and scatter views.",
                    category="refined",
                ),
                PromptSuggestion(
                    prompt=f"Time trend and outlier summary for {q}",
                    reason="Highlights temporal progression if a date/year column exists in the Kaggle CSV.",
                    category="deep_dive",
                ),
                PromptSuggestion(
                    prompt=f"Compare top 5 categories in {q}",
                    reason="Produces concise categorical comparison charts.",
                    category="comparison",
                ),
            ]
            report = PromptQualityReport(
                quality=quality,
                feedback=feedback,
                detected_domain="kaggle",
                alternate_prompts=suggestions,
            )
        else:
            quality = "ambiguous"
            feedback = (
                "Your prompt doesn't specify a stock ticker, public indicator/country, Kaggle dataset topic, or uploaded CSV. "
                "Loaded a small built-in sample dataset so you can test the 3-agent pipeline safely, "
                "or click one of the specific alternate prompts below."
            )
            suggestions = [
                PromptSuggestion(
                    prompt="Last 2 years NVDA share price, volatility, and daily return distribution",
                    reason="Fetches a small ~500-row NVIDIA stock sample via yfinance.",
                    category="refined",
                ),
                PromptSuggestion(
                    prompt="Ethiopia child birth rate, fertility, and under-5 mortality analysis (2000–2023)",
                    reason="Fetches a compact ~24-row demographic & health sample from World Bank.",
                    category="refined",
                ),
                PromptSuggestion(
                    prompt="Titanic passenger survival analysis from Kaggle",
                    reason="Downloads a bounded sample CSV directly from Kaggle.",
                    category="deep_dive",
                ),
                PromptSuggestion(
                    prompt="Netflix movies and TV shows Kaggle dataset analysis",
                    reason="Explores categorical breakdown and release-year trends from Kaggle.",
                    category="comparison",
                ),
            ]
            report = PromptQualityReport(
                quality="ambiguous",
                feedback=feedback,
                detected_domain="general",
                alternate_prompts=suggestions,
            )

    report_dict = report.model_dump()
    _set_state(tool_context, {"prompt_quality": report_dict})
    return report_dict


def _generate_synthetic_stock_sample(ticker: str, period: str, max_rows: int) -> pd.DataFrame:
    """Deterministic small sample fallback when offline or rate-limited."""
    days_map = {"3mo": 63, "6mo": 126, "1y": 252, "2y": 500, "5y": 500}
    n_days = min(days_map.get(period, 252), max_rows)
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    base_price = 120.0 if ticker == "NVDA" else 175.0
    returns = rng.normal(loc=0.0012, scale=0.024, size=n_days)
    close = base_price * np.exp(np.cumsum(returns))
    open_p = close * (1 + rng.normal(0, 0.006, size=n_days))
    high_p = np.maximum(open_p, close) * (1 + rng.uniform(0.002, 0.018, size=n_days))
    low_p = np.minimum(open_p, close) * (1 - rng.uniform(0.002, 0.018, size=n_days))
    volume = rng.integers(25_000_000, 95_000_000, size=n_days)
    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": np.round(open_p, 2),
            "High": np.round(high_p, 2),
            "Low": np.round(low_p, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
        }
    )
    df["Daily_Return_Pct"] = np.round(df["Close"].pct_change().fillna(0.0) * 100.0, 4)
    return df


def fetch_stock_data(
    ticker: str,
    period: str = "2y",
    max_rows: int = 500,
    session_id: str | None = None,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Fetch bounded stock OHLCV sample data via yfinance and save to session raw.csv."""
    sid = _get_session_id(tool_context, session_id)
    max_rows = max(20, min(int(max_rows), settings.max_sample_rows))
    clean_ticker = ticker.strip().upper()

    try:
        hist = yf.Ticker(clean_ticker).history(period=period, interval=settings.default_stock_interval, auto_adjust=True)
        if hist is None or hist.empty:
            raise ValueError(f"No rows returned from yfinance for '{clean_ticker}'. Verify the ticker symbol.")
        df = hist.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        df["Date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
        keep_cols = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep_cols].copy()
        for c in ["Open", "High", "Low", "Close"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").round(2)
        if "Volume" in df.columns:
            df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype(int)
        df["Daily_Return_Pct"] = (df["Close"].pct_change().fillna(0.0) * 100.0).round(4)
    except Exception as exc:
        raise ValueError(f"Could not fetch live stock data for '{clean_ticker}': {exc}") from exc

    total_available = len(df)
    sampled = False
    if len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)
        sampled = True

    out_path = _session_dir(sid) / "raw.csv"
    df.to_csv(out_path, index=False)

    sample_note = (
        f"Loaded {len(df)} trading-day rows (capped at {max_rows} max sample rows)."
        if sampled
        else f"Loaded compact {period} sample ({len(df)} trading-day rows)."
    )

    source_desc = f"{clean_ticker} stock historical sample ({period}, daily OHLCV)"

    sample_info = SampleInfo(
        total_rows_available=total_available,
        rows_loaded=len(df),
        sampled=sampled,
        sample_note=sample_note,
        data_origin="live_yfinance",
        dataset_path=str(out_path),
    ).model_dump()
    schema_summary = _build_schema_summary(df)

    _set_state(
        tool_context,
        {
            "session_id": sid,
            "dataset_path": str(out_path),
            "source_description": source_desc,
            "schema_summary": schema_summary,
            "sample_info": sample_info,
            "domain": "stock",
        },
    )

    return {
        "session_id": sid,
        "dataset_path": str(out_path),
        "source_description": source_desc,
        "sample_info": sample_info,
        "schema_summary": schema_summary,
    }


def _normalize_country_iso3(country_code: str, country_name: str) -> tuple[str, str]:
    raw_code = (country_code or "").strip()
    raw_name = (country_name or "").strip()
    for candidate in (raw_code.lower(), raw_name.lower()):
        if candidate in COUNTRY_TO_ISO3:
            return COUNTRY_TO_ISO3[candidate]
    if re.fullmatch(r"[A-Za-z]{2,3}", raw_code):
        return raw_code.upper(), (raw_name or raw_code.upper())
    # Dynamic World Bank country lookup as last resort
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get("https://api.worldbank.org/v2/country?format=json&per_page=350")
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list) and len(data) >= 2:
                    target = (raw_name or raw_code).lower()
                    for c in data[1]:
                        cname = str(c.get("name", "")).lower()
                        if target and (target == cname or target in cname):
                            return str(c["id"]), str(c["name"])
    except Exception:
        pass
    return raw_code.upper() or "WLD", (raw_name or raw_code or "World")


def fetch_world_bank_sample(
    country_code: str = "ETH",
    country_name: str = "Ethiopia",
    topic_key: str = "child_birth",
    start_year: int = 2000,
    end_year: int = 2024,
    max_rows: int = 500,
    session_id: str | None = None,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Fetch a compact multi-indicator annual sample from the World Bank API."""
    sid = _get_session_id(tool_context, session_id)
    max_rows = max(20, min(int(max_rows), settings.max_sample_rows))
    norm_code, norm_name = _normalize_country_iso3(country_code, country_name)
    indicators = TOPIC_INDICATOR_BUNDLES.get(topic_key, TOPIC_INDICATOR_BUNDLES["child_birth"])

    merged: dict[int, dict[str, Any]] = {}
    used_fallback = False

    try:
        with httpx.Client(timeout=15.0) as client:
            for ind_code, col_name in indicators:
                url = (
                    f"https://api.worldbank.org/v2/country/{norm_code}/indicator/{ind_code}"
                    f"?format=json&per_page=100&date={start_year}:{end_year}"
                )
                try:
                    resp = client.get(url)
                    resp.raise_for_status()
                    payload = resp.json()
                except Exception:
                    continue
                if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
                    continue
                for entry in payload[1]:
                    val = entry.get("value")
                    yr = entry.get("date")
                    if val is None or yr is None:
                        continue
                    year_int = int(yr)
                    row = merged.setdefault(year_int, {"Year": year_int, "Country": norm_name})
                    row[col_name] = round(float(val), 3)
        if not merged:
            raise ValueError(f"World Bank API returned no data for '{norm_code}' ({topic_key}).")
        df = pd.DataFrame(sorted(merged.values(), key=lambda r: r["Year"]))
    except Exception as exc:
        if norm_code == "ETH" and topic_key == "child_birth":
            used_fallback = True
            df = pd.DataFrame(ETHIOPIA_FALLBACK_SERIES)
            df.insert(1, "Country", "Ethiopia")
        elif settings.has_kaggle_credentials():
            return fetch_kaggle_dataset_sample(
                query=f"{norm_name} {topic_key.replace('_', ' ')}",
                max_rows=max_rows,
                session_id=sid,
                tool_context=tool_context,
            )
        else:
            raise ValueError(f"Could not fetch live World Bank data for {norm_name} ({norm_code}): {exc}") from exc

    # Also add a derived categorical Era column with <= 4 buckets for clean part-to-whole/comparison views
    if "Year" in df.columns and len(df) >= 4:
        df["Decade_Cohort"] = pd.cut(
            df["Year"],
            bins=[1999, 2009, 2019, 2030],
            labels=["2000s", "2010s", "2020s"],
        ).astype(str)

    total_available = len(df)
    sampled = False
    if len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)
        sampled = True

    out_path = _session_dir(sid) / "raw.csv"
    df.to_csv(out_path, index=False)

    sample_note = f"Compact World Bank annual sample ({len(df)} rows, {start_year}–{end_year})."
    if used_fallback:
        sample_note += " (Used built-in reference sample because live World Bank API was unreachable.)"

    source_desc = f"{norm_name} {topic_key.replace('_', ' ')} indicators ({start_year}–{end_year})"
    sample_info = SampleInfo(
        total_rows_available=total_available,
        rows_loaded=len(df),
        sampled=sampled,
        sample_note=sample_note,
        data_origin="offline_fallback" if used_fallback else "live_world_bank",
        dataset_path=str(out_path),
    ).model_dump()
    schema_summary = _build_schema_summary(df)

    _set_state(
        tool_context,
        {
            "session_id": sid,
            "dataset_path": str(out_path),
            "source_description": source_desc,
            "schema_summary": schema_summary,
            "sample_info": sample_info,
            "domain": "demographics_health",
        },
    )
    return {
        "session_id": sid,
        "dataset_path": str(out_path),
        "source_description": source_desc,
        "sample_info": sample_info,
        "schema_summary": schema_summary,
    }


def load_built_in_sample(
    max_rows: int = 500,
    session_id: str | None = None,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Load a small built-in multi-column sample CSV when user prompt is generic."""
    sid = _get_session_id(tool_context, session_id)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="W")
    regions = ["North America", "Europe", "Asia Pacific", "Latin America"]
    categories = ["Cloud", "Analytics", "Security", "AI Tools"]
    rows = []
    for i, dt in enumerate(dates):
        reg = regions[i % len(regions)]
        cat = categories[(i // 2) % len(categories)]
        rev = float(np.round(45_000 + i * 280 + rng.normal(0, 4500), 2))
        cost = float(np.round(rev * rng.uniform(0.45, 0.68), 2))
        rows.append(
            {
                "Date": dt.strftime("%Y-%m-%d"),
                "Region": reg,
                "Product_Line": cat,
                "Revenue_USD": rev,
                "Cost_USD": cost,
                "Active_Customers": int(rng.integers(120, 640)),
            }
        )
    df = pd.DataFrame(rows).head(min(max_rows, len(rows)))
    out_path = _session_dir(sid) / "raw.csv"
    df.to_csv(out_path, index=False)

    sample_info = SampleInfo(
        total_rows_available=len(rows),
        rows_loaded=len(df),
        sampled=False,
        sample_note=f"Loaded built-in sample dataset ({len(df)} weekly records).",
        data_origin="demo_sample",
        dataset_path=str(out_path),
    ).model_dump()
    schema_summary = _build_schema_summary(df)
    source_desc = "Built-in SaaS Revenue & Regional Sample (120 weekly records)"

    _set_state(
        tool_context,
        {
            "session_id": sid,
            "dataset_path": str(out_path),
            "source_description": source_desc,
            "schema_summary": schema_summary,
            "sample_info": sample_info,
            "domain": "general",
        },
    )
    return {
        "session_id": sid,
        "dataset_path": str(out_path),
        "source_description": source_desc,
        "sample_info": sample_info,
        "schema_summary": schema_summary,
    }


def load_session_csv(
    session_id: str,
    max_rows: int = 500,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Inspect an already-uploaded session raw.csv (already capped on upload) and populate state."""
    raw_path = _session_dir(session_id) / "raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"No uploaded CSV found for session '{session_id}'.")
    df = pd.read_csv(raw_path)
    total_rows = len(df)
    sampled = False
    if len(df) > max_rows:
        df = df.head(max_rows)
        df.to_csv(raw_path, index=False)
        sampled = True

    sample_info = SampleInfo(
        total_rows_available=total_rows,
        rows_loaded=len(df),
        sampled=sampled,
        sample_note=f"Using uploaded CSV sample ({len(df)} rows).",
        data_origin="uploaded_csv",
        dataset_path=str(raw_path),
    ).model_dump()
    schema_summary = _build_schema_summary(df)
    source_desc = f"Uploaded CSV dataset (session {session_id})"

    _set_state(
        tool_context,
        {
            "session_id": session_id,
            "dataset_path": str(raw_path),
            "source_description": source_desc,
            "schema_summary": schema_summary,
            "sample_info": sample_info,
            "domain": "custom_csv",
        },
    )
    return {
        "session_id": session_id,
        "dataset_path": str(raw_path),
        "source_description": source_desc,
        "sample_info": sample_info,
        "schema_summary": schema_summary,
    }

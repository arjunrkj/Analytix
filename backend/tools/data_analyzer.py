from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas import AnalysisPayload, ColumnProfile, KPI


def _is_additive_metric(col_name: str, series: pd.Series) -> bool:
    """Heuristic for whether a numeric metric sums meaningfully across categories."""
    if (series.dropna() < 0).any():
        return False
    non_additive_hints = ("rate", "pct", "percent", "ratio", "price", "close", "open", "high", "low", "mortality", "fertility", "index", "avg", "mean")
    lower = col_name.lower()
    return not any(h in lower for h in non_additive_hints)


def _profile_columns(df: pd.DataFrame) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    n_rows = max(len(df), 1)

    # Check if there is at least one additive positive metric for part-to-whole evaluation
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c.lower() != "year"]
    has_additive_metric = any(_is_additive_metric(c, df[c]) for c in numeric_cols)

    for col in df.columns:
        s = df[col]
        col_lower = str(col).lower()
        cardinality = int(s.nunique(dropna=True))
        null_count = int(s.isna().sum())
        samples = [str(v) for v in s.dropna().head(3).tolist()]

        if col_lower in {"date", "timestamp", "datetime", "year"} or pd.api.types.is_datetime64_any_dtype(s):
            sem = "temporal"
            part_of_whole = False
        elif pd.api.types.is_numeric_dtype(s):
            if col_lower in {"sr no", "sr_no", "s.no", "sno", "index", "unnamed: 0", "id", "passengerid"} or col_lower.endswith("_id"):
                sem = "identifier"
            elif cardinality <= 10 and ("year" in col_lower or "code" in col_lower or "id" in col_lower):
                sem = "categorical" if "year" not in col_lower else "temporal"
            else:
                sem = "continuous_numeric"
            part_of_whole = False
        else:
            # Try parsing string dates
            parsed_dates = False
            if any(k in col_lower for k in ("date", "time", "month", "day")):
                try:
                    pd.to_datetime(s.dropna().head(20), format="mixed")
                    parsed_dates = True
                except Exception:
                    parsed_dates = False
            if parsed_dates:
                sem = "temporal"
                part_of_whole = False
            elif cardinality > max(25, int(0.8 * n_rows)) and cardinality > 15:
                sem = "identifier"
                part_of_whole = False
            else:
                sem = "categorical"
                part_of_whole = bool(2 <= cardinality <= 6 and has_additive_metric)

        profiles.append(
            ColumnProfile(
                name=str(col),
                semantic_type=sem,
                dtype=str(s.dtype),
                cardinality=cardinality,
                null_count=null_count,
                is_part_of_whole=part_of_whole,
                sample_values=samples,
            )
        )
    return profiles


def _downsample_indices(n: int, max_points: int = 120) -> list[int]:
    if n <= max_points:
        return list(range(n))
    return np.linspace(0, n - 1, max_points, dtype=int).tolist()


def _compute_kpis(df: pd.DataFrame, domain: str, profiles: list[ColumnProfile]) -> list[KPI]:
    kpis: list[KPI] = []
    numeric_cols = [p.name for p in profiles if p.semantic_type == "continuous_numeric"]

    if domain == "stock" and "Close" in df.columns and len(df) >= 2:
        close = df["Close"].astype(float)
        first_close = float(close.iloc[0])
        last_close = float(close.iloc[-1])
        total_ret = ((last_close / first_close) - 1.0) * 100.0 if first_close else 0.0
        returns = df["Daily_Return_Pct"].astype(float) if "Daily_Return_Pct" in df.columns else close.pct_change().fillna(0.0) * 100.0
        ann_vol = float(returns.std() * np.sqrt(252))
        running_max = close.cummax()
        drawdown = ((close / running_max) - 1.0) * 100.0
        max_dd = float(drawdown.min())
        avg_vol = float(df["Volume"].mean()) if "Volume" in df.columns else 0.0

        kpis = [
            KPI(label="Latest Close", value=f"${last_close:,.2f}", delta=f"{total_ret:+.1f}% period", description="Most recent closing price in sample"),
            KPI(label="Period High / Low", value=f"${close.max():,.2f} / ${close.min():,.2f}", description="Price range across sampled window"),
            KPI(label="Annualized Volatility", value=f"{ann_vol:.1f}%", description="Daily return std dev × √252"),
            KPI(label="Max Drawdown", value=f"{max_dd:.1f}%", description="Peak-to-trough decline during period"),
            KPI(label="Avg Daily Volume", value=f"{avg_vol / 1e6:.1f}M" if avg_vol >= 1e6 else f"{avg_vol:,.0f}", description="Mean daily shares traded"),
        ]
        return kpis

    if domain == "demographics_health" and numeric_cols:
        primary = numeric_cols[0]
        s = df[primary].dropna().astype(float)
        if len(s) >= 2:
            first_v, last_v = float(s.iloc[0]), float(s.iloc[-1])
            pct_chg = ((last_v - first_v) / abs(first_v)) * 100.0 if first_v else 0.0
            kpis.append(
                KPI(
                    label=primary.replace("_", " "),
                    value=f"{last_v:,.2f}",
                    delta=f"{pct_chg:+.1f}% since start",
                    description=f"Latest value (min {s.min():.2f}, max {s.max():.2f})",
                )
            )
        for sec in numeric_cols[1:3]:
            s2 = df[sec].dropna().astype(float)
            if len(s2) >= 2:
                f2, l2 = float(s2.iloc[0]), float(s2.iloc[-1])
                chg2 = ((l2 - f2) / abs(f2)) * 100.0 if f2 else 0.0
                kpis.append(
                    KPI(
                        label=sec.replace("_", " "),
                        value=f"{l2:,.2f}",
                        delta=f"{chg2:+.1f}% since start",
                        description=f"Mean across period: {s2.mean():,.2f}",
                    )
                )
        kpis.append(KPI(label="Observations", value=str(len(df)), description="Clean annual records analyzed"))
        return kpis

    # Generic tabular dataset KPIs
    kpis.append(KPI(label="Sample Rows", value=f"{len(df):,}", description=f"{len(df.columns)} columns profiled"))
    for col in numeric_cols[:3]:
        s = df[col].dropna().astype(float)
        if len(s):
            kpis.append(
                KPI(
                    label=f"Mean {col.replace('_', ' ')}",
                    value=f"{s.mean():,.2f}",
                    description=f"Median {s.median():,.2f} (Min {s.min():,.2f}, Max {s.max():,.2f})",
                )
            )
    return kpis[:5]


def _build_chart_candidates(
    df: pd.DataFrame,
    domain: str,
    profiles: list[ColumnProfile],
) -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    temporal_cols = [p.name for p in profiles if p.semantic_type == "temporal"]
    numeric_cols = [p.name for p in profiles if p.semantic_type == "continuous_numeric"]
    cat_cols = [p.name for p in profiles if p.semantic_type == "categorical"]

    # 1. Time series candidate
    if temporal_cols and numeric_cols:
        t_col = temporal_cols[0]
        df_sorted = df.sort_values(t_col).reset_index(drop=True)
        idx = _downsample_indices(len(df_sorted), max_points=120)
        sub = df_sorted.iloc[idx]
        if domain == "stock" and "Close" in numeric_cols:
            y_cols = ["Close"]
        else:
            y_cols = numeric_cols[:2]
        points = []
        for _, row in sub.iterrows():
            pt: dict[str, Any] = {t_col: str(row[t_col])}
            for yc in y_cols:
                val = row[yc]
                pt[yc] = None if pd.isna(val) else round(float(val), 3)
            points.append(pt)
        candidates["time_series"] = {
            "recommended_type": "area" if domain == "stock" else "line",
            "x_key": t_col,
            "y_keys": y_cols,
            "data": points,
        }

    # 2. Histogram candidate for continuous numeric distribution
    hist_col = None
    if domain == "stock" and "Daily_Return_Pct" in numeric_cols:
        hist_col = "Daily_Return_Pct"
    elif numeric_cols:
        hist_col = numeric_cols[0]

    if hist_col:
        vals = df[hist_col].dropna().astype(float).to_numpy()
        if len(vals) >= 5:
            n_bins = min(14, max(6, int(np.sqrt(len(vals)))))
            counts, edges = np.histogram(vals, bins=n_bins)
            bins_data = []
            for i in range(len(counts)):
                bins_data.append(
                    {
                        "bin_range": f"{edges[i]:.2f} to {edges[i + 1]:.2f}",
                        "midpoint": round(float((edges[i] + edges[i + 1]) / 2.0), 3),
                        "count": int(counts[i]),
                    }
                )
            candidates["histogram"] = {
                "recommended_type": "histogram",
                "target_column": hist_col,
                "x_key": "bin_range",
                "y_keys": ["count"],
                "data": bins_data,
            }

    # 3. Categorical breakdown candidate(s) (skip single-value columns with cardinality < 2)
    metric_col = next((c for c in numeric_cols if _is_additive_metric(c, df[c])), numeric_cols[0] if numeric_cols else None)
    for cat_p in [p for p in profiles if p.semantic_type == "categorical" and p.cardinality >= 2][:2]:
        cat_col = cat_p.name
        if metric_col:
            use_sum = _is_additive_metric(metric_col, df[metric_col]) and cat_p.is_part_of_whole
            agg_series = (
                df.groupby(cat_col, dropna=True)[metric_col].sum()
                if use_sum
                else df.groupby(cat_col, dropna=True)[metric_col].mean()
            )
            agg_name = f"{'Total' if use_sum else 'Avg'}_{metric_col}"
            agg_df = agg_series.sort_values(ascending=False).head(12).reset_index()
            agg_df.columns = [cat_col, agg_name]
            agg_df[agg_name] = agg_df[agg_name].round(2)
        else:
            agg_name = "count"
            agg_df = df[cat_col].value_counts().head(12).reset_index()
            agg_df.columns = [cat_col, agg_name]
            use_sum = cat_p.cardinality <= 6

        rec_type = "pie" if (cat_p.cardinality <= 6 and cat_p.is_part_of_whole and use_sum) else "bar"
        candidates[f"categorical_{cat_col}"] = {
            "recommended_type": rec_type,
            "category_column": cat_col,
            "cardinality": cat_p.cardinality,
            "is_part_of_whole": cat_p.is_part_of_whole,
            "x_key": cat_col,
            "y_keys": [agg_name],
            "data": agg_df.to_dict(orient="records"),
        }

    # 4. Scatter correlation candidate (when >= 2 continuous numeric columns exist)
    if len(numeric_cols) >= 2:
        if domain == "stock" and "Close" in numeric_cols and "Volume" in numeric_cols:
            x_col, y_col = "Close", "Volume"
        else:
            # Pick the two non-identical numeric cols with highest variance/interest
            x_col = numeric_cols[0]
            y_col = numeric_cols[1]
        pair_df = df[[x_col, y_col]].dropna().astype(float)
        if len(pair_df) >= 5:
            corr = float(pair_df[x_col].corr(pair_df[y_col]))
            if np.isnan(corr):
                corr = 0.0
            idx = _downsample_indices(len(pair_df), max_points=120)
            sub_pair = pair_df.iloc[idx]
            candidates["scatter"] = {
                "recommended_type": "scatter",
                "x_key": x_col,
                "y_keys": [y_col],
                "pearson_r": round(corr, 3),
                "data": [
                    {x_col: round(float(r[x_col]), 3), y_col: round(float(r[y_col]), 3)}
                    for _, r in sub_pair.iterrows()
                ],
            }

    return candidates


def analyze_dataset(
    dataset_path: str | None = None,
    domain: str | None = None,
    session_id: str | None = None,
    tool_context: Any | None = None,
) -> dict[str, Any]:
    """Read raw.csv from session.state (or path), clean, profile, and compute compact chart-ready JSON."""
    state = getattr(tool_context, "state", {}) if tool_context is not None else {}
    resolved_path = dataset_path or state.get("dataset_path")
    if not resolved_path:
        raise ValueError("dataset_path not found in arguments or session.state")

    csv_file = Path(resolved_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_file}")

    sid = session_id or state.get("session_id") or csv_file.parent.name
    resolved_domain = domain or state.get("domain") or "general"

    df = pd.read_csv(csv_file)
    initial_rows = len(df)
    df = df.drop_duplicates().dropna(how="all").reset_index(drop=True)
    cleaned_dropped = initial_rows - len(df)

    # Parse obvious date columns cleanly for sorting
    for col in df.columns:
        if str(col).lower() in {"date", "timestamp", "datetime"}:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() >= max(1, len(df) // 2):
                df[col] = parsed.dt.strftime("%Y-%m-%d")

    profiles = _profile_columns(df)
    kpis = _compute_kpis(df, resolved_domain, profiles)
    chart_candidates = _build_chart_candidates(df, resolved_domain, profiles)

    notes = [
        f"Cleaned dataset: {len(df)} rows × {len(df.columns)} columns ({cleaned_dropped} duplicate/empty rows removed).",
        "All chart series are pre-aggregated/downsampled to keep LLM context compact.",
    ]
    if "scatter" in chart_candidates:
        notes.append(
            f"Correlation between {chart_candidates['scatter']['x_key']} and "
            f"{chart_candidates['scatter']['y_keys'][0]}: r = {chart_candidates['scatter']['pearson_r']}."
        )

    payload = AnalysisPayload(
        session_id=str(sid),
        domain=str(resolved_domain),
        row_count=len(df),
        column_count=len(df.columns),
        cleaned_rows_dropped=cleaned_dropped,
        columns=profiles,
        kpis=kpis,
        chart_candidates=chart_candidates,
        summary_notes=notes,
    ).model_dump()

    out_json = csv_file.parent / "analysis_payload.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if tool_context is not None and hasattr(tool_context, "state"):
        tool_context.state["analysis_payload"] = payload

    return {
        "session_id": sid,
        "domain": resolved_domain,
        "row_count": len(df),
        "column_count": len(df.columns),
        "kpis": payload["kpis"],
        "available_chart_candidates": list(chart_candidates.keys()),
        "summary_notes": notes,
    }

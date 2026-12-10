from __future__ import annotations

import html
import json
from pathlib import Path

from schemas import DashboardSpec


def export_dashboard_html(spec: DashboardSpec, out_path: str | Path) -> Path:
    """Export a standalone interactive HTML report (using Plotly CDN) from DashboardSpec."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    kpi_cards = "\n".join(
        f"""
        <div class="kpi">
          <div class="kpi-label">{html.escape(k.label)}</div>
          <div class="kpi-value">{html.escape(k.value)}</div>
          <div class="kpi-delta">{html.escape(k.delta or k.description or '')}</div>
        </div>
        """
        for k in spec.kpis
    )

    alt_items = ""
    if spec.prompt_quality and spec.prompt_quality.alternate_prompts:
        items = "".join(
            f"<li><strong>{html.escape(s.prompt)}</strong><br><small>{html.escape(s.reason)}</small></li>"
            for s in spec.prompt_quality.alternate_prompts
        )
        alt_items = f"<div class='card'><h3>Alternate Prompt Ideas</h3><ul>{items}</ul></div>"

    charts_json = json.dumps([c.model_dump() for c in spec.charts])

    content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{html.escape(spec.title)}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 20px 0; }}
    .kpi, .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
    .kpi-label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
    .kpi-value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
    .kpi-delta {{ font-size: 12px; color: #38bdf8; margin-top: 4px; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 18px; margin-top: 20px; }}
    .rationale {{ font-size: 12px; color: #94a3b8; margin-bottom: 10px; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>{html.escape(spec.title)}</h1>
    <p>{html.escape(spec.executive_summary)}</p>
    <p><small>Source: {html.escape(spec.source_description)} | Mode: {html.escape(spec.execution_mode)}</small></p>
    <div class="kpis">{kpi_cards}</div>
    {alt_items}
    <div class="charts" id="charts"></div>
  </div>
  <script>
    const charts = {charts_json};
    const container = document.getElementById("charts");
    charts.forEach((c, idx) => {{
      const card = document.createElement("div");
      card.className = "card";
      card.innerHTML = `<h3>${{c.title}} (${{c.type}})</h3><div class="rationale">${{c.rationale}}</div><div id="plot-${{idx}}" style="height:320px;"></div>`;
      container.appendChild(card);
      const x = c.data.map(d => d[c.x_key]);
      const traces = [];
      if (c.type === "pie") {{
        traces.push({{ type: "pie", labels: x, values: c.data.map(d => d[c.y_keys[0]]), hole: 0.4 }});
      }} else if (c.type === "scatter") {{
        traces.push({{ type: "scatter", mode: "markers", x: x, y: c.data.map(d => d[c.y_keys[0]]), name: c.y_keys[0] }});
      }} else if (c.type === "bar" || c.type === "histogram") {{
        c.y_keys.forEach(yk => traces.push({{ type: "bar", x: x, y: c.data.map(d => d[yk]), name: yk }}));
      }} else {{
        c.y_keys.forEach(yk => traces.push({{ type: "scatter", mode: "lines", fill: c.type === "area" ? "tozeroy" : "none", x: x, y: c.data.map(d => d[yk]), name: yk }}));
      }}
      Plotly.newPlot(`plot-${{idx}}`, traces, {{
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: {{ color: "#e2e8f0" }},
        margin: {{ t: 10, r: 15, b: 45, l: 50 }}
      }});
    }});
  </script>
</body>
</html>"""
    path.write_text(content, encoding="utf-8")
    return path

from __future__ import annotations

import asyncio
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents.pipeline import stream_analysis_pipeline
from schemas import DashboardSpec
from utils.html_export import export_dashboard_html
from utils.pdf_export import export_dashboard_pdf


app = typer.Typer(add_completion=False, help="Multi-Agent Data Analysis CLI")
console = Console()


async def _run_cli_async(
    prompt: str,
    session_id: str | None,
    max_rows: int,
    use_llm: bool,
) -> DashboardSpec | None:
    final_spec: DashboardSpec | None = None
    with console.status("[bold cyan]Starting 3-agent pipeline...[/bold cyan]") as status:
        async for evt in stream_analysis_pipeline(
            prompt=prompt,
            session_id=session_id,
            max_rows=max_rows,
            use_llm=use_llm,
        ):
            event_type = evt.get("event")
            msg = evt.get("message", "")
            if event_type == "agent_started":
                status.update(f"[bold cyan]{msg}[/bold cyan]")
                console.print(f"[cyan]->[/cyan] {msg}")
            elif event_type == "agent_completed":
                console.print(f"[green][OK][/green] {msg}")
            elif event_type == "warning":
                console.print(f"[yellow][!][/yellow] {msg}")
            elif event_type == "pipeline_completed":
                final_spec = DashboardSpec.model_validate(evt["dashboard"])
    return final_spec


@app.command()
def analyze(
    prompt: str = typer.Argument(..., help="Natural-language analysis prompt, e.g. 'last 2 years of AAPL stock'"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Optional existing session ID"),
    max_rows: int = typer.Option(500, "--max-rows", min=20, max=2000, help="Sample row cap to keep downloads small"),
    local_only: bool = typer.Option(False, "--local-only", help="Run deterministic local pipeline without LLM API calls"),
    export_html: Optional[Path] = typer.Option(None, "--export-html", help="Export standalone HTML dashboard report"),
    export_pdf: Optional[Path] = typer.Option(None, "--export-pdf", help="Export PDF analysis report"),
    open_browser: bool = typer.Option(False, "--open-browser", help="Open exported HTML report in browser"),
) -> None:
    """Run the 3-agent analysis pipeline from the terminal."""
    console.print(Panel.fit(f"[bold]Query:[/bold] {prompt}\n[dim]Sample cap: {max_rows} rows[/dim]", title="Multi-Agent Analysis"))
    spec = asyncio.run(_run_cli_async(prompt=prompt, session_id=session_id, max_rows=max_rows, use_llm=not local_only))
    if spec is None:
        console.print("[red]Pipeline failed to return a DashboardSpec.[/red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold green]{spec.title}[/bold green]")
    console.print(f"[dim]Mode: {spec.execution_mode} | Session: {spec.session_id}[/dim]")
    if spec.sample_info:
        console.print(f"[dim]{spec.sample_info.sample_note}[/dim]")
    console.print(f"\n{spec.executive_summary}\n")

    # KPI Summary Table
    kpi_table = Table(title="KPI Summary")
    kpi_table.add_column("Metric", style="cyan", no_wrap=True)
    kpi_table.add_column("Value", style="bold white")
    kpi_table.add_column("Delta / Note", style="magenta")
    for k in spec.kpis:
        kpi_table.add_row(k.label, k.value, k.delta or k.description or "")
    console.print(kpi_table)

    # Selected Charts Table
    chart_table = Table(title="Agent 3 — Selected Visualizations & Rationales")
    chart_table.add_column("Chart", style="cyan")
    chart_table.add_column("Type", style="yellow")
    chart_table.add_column("Rationale", style="white")
    for c in spec.charts:
        chart_table.add_row(c.title, c.type, c.rationale)
    console.print(chart_table)

    # Alternate Prompt Ideas from Agent 1
    if spec.prompt_quality and spec.prompt_quality.alternate_prompts:
        console.print(f"\n[bold]Prompt Feedback ({spec.prompt_quality.quality}):[/bold] {spec.prompt_quality.feedback}")
        alt_table = Table(title="Agent 1 — Alternate Prompt Ideas")
        alt_table.add_column("Category", style="green")
        alt_table.add_column("Prompt", style="bold white")
        alt_table.add_column("Why try it", style="dim")
        for s in spec.prompt_quality.alternate_prompts:
            alt_table.add_row(s.category, s.prompt, s.reason)
        console.print(alt_table)

    if spec.key_findings:
        console.print("\n[bold cyan]Agent 3 — Key Findings:[/bold cyan]")
        for item in spec.key_findings:
            console.print(f"  * {item}")
    if spec.recommendations:
        console.print("\n[bold cyan]Recommendations:[/bold cyan]")
        for rec in spec.recommendations:
            console.print(f"  * {rec}")

    if export_html is not None:
        out = export_dashboard_html(spec, export_html)
        console.print(f"\n[green]Exported HTML report to:[/green] {out.resolve()}")
        if open_browser:
            webbrowser.open(out.resolve().as_uri())

    if export_pdf is not None:
        out_pdf = export_dashboard_pdf(spec, export_pdf)
        console.print(f"[green]Exported PDF report to:[/green] {out_pdf.resolve()}")


if __name__ == "__main__":
    app()

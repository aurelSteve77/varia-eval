"""``varia-eval`` command line."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from varia_eval.runner import run_split

app = typer.Typer(help="Evaluate agents and baselines on varia-bench.")
console = Console()


@app.callback()
def main() -> None:
    """Keep sub-commands explicit (``<cli> <command>``) even when there is only one."""


@app.command()
def run(
    bench: Path,
    agent: str = typer.Option("heuristic", help="'heuristic' or a model name served at base-url."),
    base_url: str = typer.Option("http://localhost:8000/v1"),
    tool_budget: int = typer.Option(30),
    out: Path = typer.Option(Path("runs/eval")),
    limit: int | None = typer.Option(None),
) -> None:
    """Evaluate one agent on one split and print the summary."""
    summary = run_split(bench, agent, out, base_url=base_url, tool_budget=tool_budget, limit=limit)
    table = Table("metric", "value")
    for key, value in asdict(summary).items():
        table.add_row(key, f"{value:.3f}" if isinstance(value, float) else str(value))
    console.print(table)


if __name__ == "__main__":
    app()

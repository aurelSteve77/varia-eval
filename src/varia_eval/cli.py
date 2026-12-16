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
    agent: str = typer.Option(
        "heuristic", help="'heuristic', 'analyst' or a model name served at base-url."
    ),
    base_url: str = typer.Option("http://localhost:8000/v1"),
    tool_budget: int = typer.Option(30),
    out: Path = typer.Option(Path("runs/eval")),
    limit: int | None = typer.Option(None),
    reasoning_effort: str | None = typer.Option(
        None, help="Sent to the model server, e.g. 'none' to turn Qwen3 thinking off on Ollama."
    ),
) -> None:
    """Evaluate one agent on one split and print the summary."""
    summary, by_level = run_split(
        bench,
        agent,
        out,
        base_url=base_url,
        tool_budget=tool_budget,
        limit=limit,
        reasoning_effort=reasoning_effort,
    )
    columns = {"all": summary} | (by_level if len(by_level) > 1 else {})
    table = Table("metric", *columns)
    for key in asdict(summary):
        cells = [asdict(s)[key] for s in columns.values()]
        table.add_row(key, *(f"{v:.3f}" if isinstance(v, float) else str(v) for v in cells))
    console.print(table)


if __name__ == "__main__":
    app()

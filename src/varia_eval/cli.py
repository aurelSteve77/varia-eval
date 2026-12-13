"""``varia-eval`` command line."""

from __future__ import annotations

from pathlib import Path

import typer

from varia_eval.runner import run_split

app = typer.Typer(help="Evaluate agents and baselines on varia-bench.")


@app.command()
def run(
    bench: Path,
    agent: str = typer.Option("heuristic", help="heuristic | base | <hub adapter id> | frontier"),
    out: Path = typer.Option(Path("runs/eval")),
    limit: int | None = typer.Option(None),
) -> None:
    """Evaluate one agent on one split."""
    run_split(bench, agent, out, limit=limit)


if __name__ == "__main__":
    app()

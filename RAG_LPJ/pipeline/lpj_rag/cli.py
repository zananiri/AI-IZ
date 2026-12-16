"""python -m lpj_rag inventory|extract|build|chunk|index|search|ask|sql|all"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

from .config import load_config

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="LPJ projects archive -> offline RAG (extraction, project registry, chunks, hybrid index).")

ConfigOpt = Annotated[Optional[Path], typer.Option("--config", "-c", help="YAML merged over config.yaml")]
ForceOpt = Annotated[bool, typer.Option("--force", help="redo work that is already cached")]


@app.command()
def inventory(config: ConfigOpt = None):
    """List, hash and de-duplicate every file; unpack zip/rar archives -> work/inventory.parquet."""
    from .extract import run_inventory

    run_inventory(load_config(config))


@app.command()
def extract(config: ConfigOpt = None, force: ForceOpt = False):
    """Text layer + OCR (eng+ara[+heb]) + docx/doc/xlsx -> work/extracted/<sha256>.json (cached)."""
    from .extract import run_extract

    run_extract(load_config(config), force=force)


@app.command()
def build(config: ConfigOpt = None):
    """Project registry, document metadata, budget tables -> work/*.parquet + reports/build_report.md."""
    from .build import run_build

    run_build(load_config(config))


@app.command()
def chunk(config: ConfigOpt = None):
    """Project cards + type-aware chunks with context headers -> work/chunks.parquet."""
    from .chunk import run_chunk

    run_chunk(load_config(config))


@app.command()
def index(config: ConfigOpt = None, force: ForceOpt = False,
          no_vectors: Annotated[bool, typer.Option("--no-vectors", help="SQLite + full-text only")] = False):
    """SQLite (projects, documents, budget lines, FTS5/BM25) + LanceDB vectors (bge-m3)."""
    from .index import run_index

    run_index(load_config(config), force=force, vectors=not no_vectors)


@app.command()
def search(query: str, config: ConfigOpt = None,
           k: Annotated[int, typer.Option("-k", help="results to show")] = 8,
           no_rerank: Annotated[bool, typer.Option("--no-rerank")] = False):
    """Hybrid retrieval (BM25 + vectors + metadata filters + reranker); prints ranked chunks."""
    from .search import Searcher

    s = Searcher(load_config(config), rerank=not no_rerank)
    res = s.search(query, k=k)
    typer.echo(f"filters: {res.filters}")
    for i, h in enumerate(res.hits, 1):
        typer.echo(f"\n[{i}] {h['score']:.3f}  {h['doc_type']}  {h['source_path']}  p.{h['page_start']}")
        typer.echo("    " + h["text"][:400].replace("\n", " "))


@app.command()
def ask(question: str, config: ConfigOpt = None,
        show_context: Annotated[bool, typer.Option("--show-context")] = False,
        model: Annotated[Optional[str], typer.Option("--model", help="Ollama model (default: llm.model)")] = None):
    """Retrieve, then answer with the local Ollama model, citing sources."""
    from .answer import answer

    cfg = load_config(config)
    if model:
        cfg["llm"]["model"] = model
    out = answer(cfg, question)
    if show_context:
        typer.echo(out["context"] + "\n" + "=" * 80)
    typer.echo(out["answer"])


@app.command()
def serve(config: ConfigOpt = None,
          host: Annotated[Optional[str], typer.Option("--host", help="default: serve.host (127.0.0.1)")] = None,
          port: Annotated[Optional[int], typer.Option("--port", help="default: serve.port (8765)")] = None):
    """Local chat service for the Codex Sentinel "LPJ RAG" tab (GET /health, POST /ask, /build)."""
    from .serve import run_serve

    run_serve(load_config(config), host, port, config_path=config)


@app.command()
def sql(query: str, config: ConfigOpt = None):
    """Run a read-only SQL query on work/lpj.sqlite (tables: projects, documents, budget_lines, chunks)."""
    from .index import run_sql

    typer.echo(run_sql(load_config(config), query))


# The steps of `all`, in order. Each is logged as "step N/6: <name>"; serve.py follows a build by
# these lines and by the "  n/total" progress lines the steps print.
BUILD_STEPS = ["Scanning folders", "Extracting text (OCR)", "Project registry", "Chunking",
               "Keyword index", "Embeddings"]


@app.command("all")
def all_(config: ConfigOpt = None, no_vectors: Annotated[bool, typer.Option("--no-vectors")] = False):
    """inventory -> extract -> build -> chunk -> index. Only new or changed files are extracted
    and only new chunks embedded; one build at a time (work/build.lock)."""
    from .build import run_build
    from .chunk import run_chunk
    from .config import paths_for
    from .extract import run_extract, run_inventory
    from .index import build_sqlite, build_vectors
    from .util import exclusive_lock, log

    cfg = load_config(config)
    steps = [lambda: run_inventory(cfg), lambda: run_extract(cfg), lambda: run_build(cfg),
             lambda: run_chunk(cfg), lambda: build_sqlite(cfg)]
    if not no_vectors:
        steps.append(lambda: build_vectors(cfg))
    try:
        with exclusive_lock(paths_for(cfg).work / "build.lock"):
            for n, step in enumerate(steps, 1):
                log(f"step {n}/{len(steps)}: {BUILD_STEPS[n - 1]}")
                step()
            log("build finished")
    except BlockingIOError:
        log("another build is already running (work/build.lock); wait for it to finish")
        raise typer.Exit(2) from None

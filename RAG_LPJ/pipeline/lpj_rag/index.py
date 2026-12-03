"""Stage 5: indexes.

work/lpj.sqlite   projects, documents, budget_lines, chunks + chunks_fts (FTS5, BM25 ranking)
work/lancedb/     the chunks with their bge-m3 vectors and the same metadata columns (for filters)
work/embeddings.parquet   vector cache keyed by the hash of the embedded text, so a rebuild only
                          embeds new or changed chunks
"""

from __future__ import annotations

import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from .config import paths_for
from .util import log, normalize_for_search


def _sqlite_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].map(lambda v: isinstance(v, (list, dict, np.ndarray, set))).any():
            out[c] = out[c].map(lambda v: json.dumps(list(v) if isinstance(v, (np.ndarray, set)) else v,
                                                     ensure_ascii=False, default=str))
    return out


def build_sqlite(cfg: dict) -> None:
    paths = paths_for(cfg)
    db_path = paths.work / cfg["index"]["sqlite"]
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    chunks = pd.read_parquet(paths.chunks)
    for name, df in [("projects", pd.read_parquet(paths.work / "projects.parquet")),
                     ("documents", pd.read_parquet(paths.documents)),
                     ("budget_lines", pd.read_parquet(paths.work / "budget_lines.parquet")),
                     ("chunks", chunks)]:
        _sqlite_frame(df).to_sql(name, con, index=False)
    con.executescript("""
        CREATE INDEX ix_chunks_id ON chunks(chunk_id);
        CREATE INDEX ix_chunks_project ON chunks(project_key);
        CREATE INDEX ix_docs_project ON documents(project_key);
        CREATE INDEX ix_budget_project ON budget_lines(project_key);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, body, refs,
            tokenize = 'unicode61 remove_diacritics 2');
    """)
    con.executemany("INSERT INTO chunks_fts(chunk_id, body, refs) VALUES (?, ?, ?)",
                    [(r.chunk_id, normalize_for_search(r.embed_text), r.ref_tokens or "")
                     for r in chunks.itertuples()])
    con.commit()
    con.close()
    log(f"sqlite: {len(chunks)} chunks indexed for BM25 -> {db_path}")


def _hash(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def load_encoder(cfg: dict, for_queries: bool = False):
    """The embedding model. For queries (search / serve) it can load in a smaller dtype
    (embed.query_dtype): half the memory, which leaves room for the LLM on the same machine;
    the index itself is always built in float32."""
    import torch
    from sentence_transformers import SentenceTransformer

    ecfg = cfg["embed"]
    device = ecfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {}
    dtype = ecfg.get("query_dtype", "float32") if for_queries else "float32"
    if dtype != "float32":
        kwargs["model_kwargs"] = {"torch_dtype": getattr(torch, dtype)}
    model = SentenceTransformer(ecfg["model"], device=device, **kwargs)
    model.max_seq_length = ecfg["max_seq_length"]
    return model


def build_vectors(cfg: dict, force: bool = False) -> None:
    import lancedb

    paths = paths_for(cfg)
    chunks = pd.read_parquet(paths.chunks)
    cache_path = paths.work / "embeddings.parquet"
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists() and not force:
        c = pd.read_parquet(cache_path)
        cache = dict(zip(c["hash"], c["vector"].map(np.asarray)))
    chunks["hash"] = chunks["embed_text"].map(_hash)
    todo = chunks[~chunks["hash"].isin(cache)].drop_duplicates("hash")
    if len(todo):
        log(f"embed: {len(todo)} new chunks with {cfg['embed']['model']} (cached: {len(chunks) - len(todo)})")
        model = load_encoder(cfg)
        # longest first keeps batches of similar length (much faster on CPU)
        todo = todo.assign(_len=todo["embed_text"].str.len()).sort_values("_len", ascending=False)
        texts, hashes = todo["embed_text"].tolist(), todo["hash"].tolist()
        bs = cfg["embed"]["batch_size"]
        for i in range(0, len(texts), bs * 8):
            vecs = model.encode(texts[i:i + bs * 8], batch_size=bs, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
            cache.update(zip(hashes[i:i + bs * 8], vecs.astype(np.float32)))
            log(f"  {min(i + bs * 8, len(texts))}/{len(texts)}")
            pd.DataFrame({"hash": list(cache), "vector": [v.tolist() for v in cache.values()]}).to_parquet(
                cache_path, index=False)
    vec = np.stack([cache[h] for h in chunks["hash"]]).astype(np.float32)
    keep = ["chunk_id", "chunk_type", "project_key", "project_title", "country", "category", "funding_year",
            "doc_id", "doc_type", "doc_date", "language", "version", "is_latest", "source_path", "file_name",
            "section_title", "page_start", "page_end", "acn_ref", "ga_ref", "entities", "stage",
            "extraction_method", "ocr_conf", "currency", "amount_total", "context_header", "text"]
    tbl = chunks[keep].copy()
    for c in ("funding_year", "page_start", "page_end"):
        tbl[c] = pd.to_numeric(tbl[c], errors="coerce").fillna(0).astype("int32")
    for c in ("ocr_conf", "amount_total"):
        tbl[c] = pd.to_numeric(tbl[c], errors="coerce").astype("float64")
    tbl["is_latest"] = tbl["is_latest"].fillna(True).astype(bool)
    for c in tbl.columns:
        if tbl[c].dtype == object:
            tbl[c] = tbl[c].fillna("").astype(str)
    tbl["vector"] = list(vec)
    db = lancedb.connect(str(paths.work / cfg["index"]["lancedb"]))
    db.create_table(cfg["index"]["table"], data=tbl, mode="overwrite")
    log(f"lancedb: {len(tbl)} rows, dim {vec.shape[1]} -> {paths.work / cfg['index']['lancedb']}")


def run_index(cfg: dict, force: bool = False, vectors: bool = True) -> None:
    build_sqlite(cfg)
    if vectors:
        build_vectors(cfg, force=force)


def run_sql(cfg: dict, query: str) -> str:
    paths = paths_for(cfg)
    con = sqlite3.connect(f"file:{(paths.work / cfg['index']['sqlite']).as_posix()}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(query, con)
    finally:
        con.close()
    with pd.option_context("display.max_rows", 200, "display.max_columns", 30, "display.width", 200,
                           "display.max_colwidth", 60):
        return df.to_string(index=False)

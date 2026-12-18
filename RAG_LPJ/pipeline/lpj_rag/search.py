"""Hybrid retrieval: BM25 (SQLite FTS5) + bge-m3 vectors (LanceDB), fused with reciprocal rank
fusion, nudged by metadata that the query names (project reference, country, year, document type),
then reranked with bge-reranker-v2-m3.

A project reference in the query (23/00116, GA 369 22, 2400125 ...) restricts retrieval to that
project; every other signal is a boost, never a hard filter, so recall is not lost to a wrong guess.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field

import pandas as pd

from .config import paths_for
from .refs import query_ref_tokens
from .util import normalize_for_search

DOC_TYPE_WORDS = {
    "acn_approval_letter": r"approv|approval letter|granted|grant letter",
    "ack_of_receipt": r"acknowledg|receipt of (the )?grant",
    "project_agreement": r"agreement|contract",
    "application_form": r"application|basic form",
    "budget": r"budget|cost breakdown",
    "invoice": r"invoice|فاتورة",
    "receipt": r"\breceipts?\b|سند قبض",
    "proforma_invoice": r"proforma|pro forma|quotation|quote|price offer",
    "narrative_report": r"final report|narrative|report",
    "financial_report": r"financial report|financial summary|expenses report",
    "endorsement_letter": r"endorse|recommendation",
    "project_description": r"description|objectives|beneficiar|context|background",
    "feasibility_study": r"feasib",
}
STOP = set("""a an the of to in on for and or is are was were be by with from at as that this which what who whom
whose when where why how do does did can could should would will shall may might much many any some all
about into than then there their them they it its our we you your i me my please show tell give list find""".split())


@dataclass
class Result:
    query: str
    filters: dict
    hits: list[dict] = field(default_factory=list)


class Searcher:
    def __init__(self, cfg: dict, rerank: bool | None = None):
        self.cfg = cfg
        self.scfg = cfg["search"]
        self.paths = paths_for(cfg)
        self.con = sqlite3.connect(f"file:{(self.paths.work / cfg['index']['sqlite']).as_posix()}?mode=ro", uri=True)
        self.con.row_factory = sqlite3.Row
        self.do_rerank = self.scfg["rerank"] if rerank is None else rerank
        self._table = self._encoder = self._reranker = None
        self.countries = list(cfg["projects"]["countries"])

    # ------------------------------------------------------------ lazy models
    @property
    def table(self):
        if self._table is None:
            import lancedb

            path = self.paths.work / self.cfg["index"]["lancedb"]
            if path.exists():
                self._table = lancedb.connect(str(path)).open_table(self.cfg["index"]["table"])
        return self._table

    @property
    def encoder(self):
        if self._encoder is None:
            from .index import load_encoder

            self._encoder = load_encoder(self.cfg, for_queries=True)
        return self._encoder

    @property
    def reranker(self):
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder

            dtype = self.scfg.get("reranker_dtype", "float32")
            kwargs = {"model_kwargs": {"torch_dtype": getattr(torch, dtype)}} if dtype != "float32" else {}
            self._reranker = CrossEncoder(self.scfg["reranker"], max_length=512, **kwargs)
        return self._reranker

    # ------------------------------------------------------------ query understanding
    def understand(self, q: str) -> dict:
        f: dict = {}
        refs = query_ref_tokens(q)
        if refs:
            rows = self.con.execute(
                "SELECT DISTINCT project_key FROM chunks WHERE " + " OR ".join(["ref_tokens LIKE ?"] * len(refs)),
                [f"%{r}%" for r in refs]).fetchall()
            keys = [r[0] for r in rows]
            if keys:
                f["project_keys"] = keys
        low = q.lower()
        f["countries"] = [c for c in self.countries if re.search(rf"\b{c.lower()}\b", low)]
        f["years"] = [int(y) for y in re.findall(r"\b(20[12]\d)\b", q)]
        f["doc_types"] = [t for t, pat in DOC_TYPE_WORDS.items() if re.search(pat, low)]
        return {k: v for k, v in f.items() if v}

    # ------------------------------------------------------------ retrievers
    def bm25(self, q: str, n: int, project_keys: list[str] | None) -> list[str]:
        words = [w for w in re.findall(r"\w+", normalize_for_search(q)) if w not in STOP and len(w) > 1]
        refs = query_ref_tokens(q)
        terms = [f'"{w}"' for w in words] + [f'refs:"{r}"' for r in refs]
        if not terms:
            return []
        sql = ("SELECT f.chunk_id FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.chunk_id "
               "WHERE chunks_fts MATCH ? ")
        args: list = [" OR ".join(terms)]
        if project_keys:
            sql += f"AND c.project_key IN ({','.join('?' * len(project_keys))}) "
            args += project_keys
        sql += "ORDER BY bm25(chunks_fts, 0.0, 1.0, 4.0) LIMIT ?"
        return [r[0] for r in self.con.execute(sql, args + [n]).fetchall()]

    def dense(self, q: str, n: int, project_keys: list[str] | None) -> list[str]:
        if self.table is None:
            return []
        vec = self.encoder.encode([q], normalize_embeddings=True)[0]
        s = self.table.search(vec).metric("cosine").limit(n).select(["chunk_id"])
        if project_keys:
            s = s.where("project_key IN (" + ",".join("'" + k.replace("'", "''") + "'" for k in project_keys) + ")",
                        prefilter=True)
        return [r["chunk_id"] for r in s.to_list()]

    # ------------------------------------------------------------ search
    def search(self, q: str, k: int | None = None) -> Result:
        k = k or self.scfg["top_k"]
        f = self.understand(q)
        n = self.scfg["candidates"]
        pk = f.get("project_keys")
        lists = [self.bm25(q, n, pk), self.dense(q, n, pk)]
        if pk and not any(lists):
            lists = [self.bm25(q, n, None), self.dense(q, n, None)]
        rrf: dict[str, float] = {}
        for lst in lists:
            for rank, cid in enumerate(lst):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.scfg["rrf_k"] + rank + 1)
        if not rrf:
            return Result(q, f)
        rows = {r["chunk_id"]: dict(r) for r in self.con.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(rrf))})", list(rrf)).fetchall()}
        for cid, row in rows.items():
            boost = 1.0
            if f.get("countries") and row["country"] in f["countries"]:
                boost += 0.15
            if f.get("years") and (row["funding_year"] in f["years"] or
                                   any(str(y) in (row["doc_date"] or "") for y in f["years"])):
                boost += 0.15
            if f.get("doc_types") and row["doc_type"] in f["doc_types"]:
                boost += 0.25
            if not row["is_latest"]:
                boost -= 0.2
            row["score"] = rrf[cid] * boost
        ranked = sorted(rows.values(), key=lambda r: r["score"], reverse=True)
        if self.do_rerank:
            top = ranked[: self.scfg["rerank_top"]]
            scores = self.reranker.predict([(q, (r["context_header"] + "\n" + r["text"])[:2000]) for r in top],
                                           batch_size=8, show_progress_bar=False)
            for r, s in zip(top, scores):
                r["score"] = float(s) + (0.05 if r["is_latest"] else -0.05)
            ranked = sorted(top, key=lambda r: r["score"], reverse=True)
        return Result(q, f, ranked[:k])

    # ------------------------------------------------------------ structured facts
    def project_cards(self, keys: list[str]) -> dict[str, str]:
        if not keys:
            return {}
        rows = self.con.execute(
            f"SELECT project_key, text FROM chunks WHERE chunk_type = 'project_card' AND project_key IN "
            f"({','.join('?' * len(keys))})", keys).fetchall()
        return {r[0]: r[1] for r in rows}

    def projects_frame(self, f: dict, keys: list[str] | None = None) -> pd.DataFrame:
        sql = ("SELECT title, donor, funders_mentioned, acn_ref, ga_ref, funding_year, country, category, stage, "
               "budget_total_local, budget_currency, budget_total_eur, amount_requested_acn, amount_approved_eur, "
               "n_documents FROM projects WHERE is_general_folder = 0")
        args: list = []
        if keys:
            sql += f" AND project_key IN ({','.join('?' * len(keys))})"
            args += keys
        else:
            if f.get("countries"):
                sql += f" AND country IN ({','.join('?' * len(f['countries']))})"
                args += f["countries"]
            if f.get("years"):
                sql += f" AND funding_year IN ({','.join('?' * len(f['years']))})"
                args += f["years"]
        df = pd.read_sql_query(sql + " ORDER BY funding_year, title", self.con, params=args)
        df["funders_mentioned"] = df["funders_mentioned"].map(
            lambda v: "; ".join(json.loads(v)) if isinstance(v, str) and v.startswith("[") else (v or ""))
        return df.rename(columns={"amount_requested_acn": "amount_requested_from_donor"})

    def donor_summary(self, f: dict) -> str:
        """Every donor in the registry with its projects: the whole list, not what retrieval found."""
        df = self.projects_frame(f)
        scope = " and ".join(x for x in (", ".join(f.get("countries", [])), ", ".join(map(str, f.get("years", [])))) if x)
        lines = [f"[DONORS] Every donor in the project registry ({len(df)} projects"
                 f"{' in ' + scope if scope else ''}; complete, unlike the excerpts):"]
        for donor, g in df.groupby(df["donor"].fillna("unknown (collection folder not mapped)"), sort=False):
            years = g["funding_year"].dropna()
            span = f"{int(years.min())}-{int(years.max())}" if len(years) else "years unknown"
            countries = ", ".join(f"{c} {n}" for c, n in g["country"].fillna("unknown").value_counts().items())
            lines.append(f"- {donor}: donor of {len(g)} projects ({span}; {countries})")
        mentioned: dict[str, list[str]] = {}
        for r in df.itertuples():
            for funder in filter(None, r.funders_mentioned.split("; ")):
                mentioned.setdefault(funder, []).append(r.title)
        if mentioned:
            lines.append("Other funders named in project documents (co-funding, an earlier grant or only a "
                         "reference: the role is not checked):")
            for funder, titles in sorted(mentioned.items(), key=lambda x: -len(x[1])):
                more = f"; and {len(titles) - 8} more" if len(titles) > 8 else ""
                lines.append(f"- {funder}: named in {len(titles)} projects: {'; '.join(titles[:8])}{more}")
        return "\n".join(lines)

"""A local HTTP service so other apps on this machine (the Codex Sentinel "LPJ RAG" tab) can chat
with the index without importing this package or its dependencies.

  GET  /health  -> {"ok": true, "projects": n, "documents": n, "chunks": n, "built_at": "..."}
                   (counts only, never document content)
  GET  /file?path=<source path as listed in the sources>  -> the original file, inline
  POST /ask     {"question": str, "history": [{"question": str, "answer": str}] | null, "model": str | null}
                (history: the chat's earlier turns, oldest first, so follow-ups are understood)
                -> newline-delimited JSON events: status, sources, delta, done, error

Binds to 127.0.0.1 by default and refuses any other address unless serve.allow_remote is true.
One question is answered at a time (the models are loaded once and shared).
"""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

import pandas as pd

from .config import paths_for
from .util import log, long_path

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _health(cfg: dict) -> dict:
    paths = paths_for(cfg)
    db = paths.work / cfg["index"]["sqlite"]
    if not db.exists():
        return {"ok": False, "error": "index not built: run `python -m lpj_rag all`"}
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("projects", "documents", "chunks")}
    finally:
        con.close()
    built = datetime.fromtimestamp(db.stat().st_mtime, timezone.utc).isoformat(timespec="minutes")
    return {"ok": True, **counts, "vectors": (paths.work / cfg["index"]["lancedb"]).exists(), "built_at": built}


def _current_path(cfg: dict, display: str, sha: dict) -> str | None:
    """Where an inventory file is now, from its display path and today's config paths -- not the
    real_path stored at inventory time, which goes stale once the folder is moved or copied to
    another PC. "a.zip!/b.pdf" lives in work/unpacked/<sha256(a.zip)[:16]>/b.pdf (extract.py)."""
    paths = paths_for(cfg)
    archive, sep, inner = display.rpartition("!/")
    if not sep:
        return str(paths.source / display)
    archive_sha = sha.get(archive)
    return str(paths.unpacked / archive_sha[:16] / inner) if archive_sha else None


def run_serve(cfg: dict, host: str | None = None, port: int | None = None) -> None:
    from .answer import answer_events
    from .search import Searcher

    scfg = cfg.get("serve") or {}
    host = host or scfg.get("host", "127.0.0.1")
    port = port or int(scfg.get("port", 8765))
    if host not in LOOPBACK and not scfg.get("allow_remote"):
        raise SystemExit(f"refusing to listen on {host}: set serve.allow_remote: true to expose the index "
                         "beyond this machine")
    lock = threading.Lock()
    state: dict = {}

    def searcher():
        if "s" not in state:
            state["s"] = Searcher(cfg)
            # sqlite connections are per-thread by default; the lock serialises access instead
            state["s"].con.close()
            db = paths_for(cfg).work / cfg["index"]["sqlite"]
            state["s"].con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, check_same_thread=False)
            state["s"].con.row_factory = sqlite3.Row
        return state["s"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):          # no request lines (they could carry questions)
            pass

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path.rstrip("/") == "/health":
                self._json(200, _health(cfg))
            elif url.path.rstrip("/") == "/file":
                self._file((parse_qs(url.query).get("path") or [""])[0])
            else:
                self._json(404, {"error": "not found"})

        def _file(self, display_path: str) -> None:
            """A source document, by the path the sources list shows. Only files in the inventory
            are served (no arbitrary paths), inline so PDFs and images open in the browser."""
            if "files" not in state:
                inv = pd.read_parquet(paths_for(cfg).inventory, columns=["path", "real_path", "kind", "sha256"])
                served = inv["kind"].isin(["document", "image"])
                state["files"] = dict(zip(inv.loc[served, "path"], inv.loc[served, "real_path"], strict=True))
                state["sha"] = dict(zip(inv["path"], inv["sha256"], strict=True))
            stored = state["files"].get(display_path)
            if not stored:
                self._json(404, {"error": "unknown file"})
                return
            candidates = (_current_path(cfg, display_path, state["sha"]), stored)
            real = next((p for p in candidates if p and os.path.isfile(long_path(p))), None)
            if real is None:
                self._json(404, {"error": "file missing on disk"})
                return
            try:
                f = open(long_path(real), "rb")  # noqa: SIM115 -- closed by the `with f:` below
            except OSError:
                self._json(404, {"error": "file missing on disk"})
                return
            with f:
                size = os.fstat(f.fileno()).st_size
                name = display_path.rsplit("/", 1)[-1]
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("Content-Disposition", f"inline; filename*=UTF-8''{quote(name)}")
                self.end_headers()
                try:
                    shutil.copyfileobj(f, self.wfile, 1 << 20)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_POST(self):
            if self.path.rstrip("/") != "/ask":
                self._json(404, {"error": "not found"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "invalid JSON"})
                return
            question = (req.get("question") or "").strip()
            if not question:
                self._json(400, {"error": "empty question"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()

            def send(event: dict) -> None:
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            if not lock.acquire(blocking=False):
                send({"event": "status", "message": "Waiting for another question to finish"})
                lock.acquire()
            try:
                history = [t for t in (req.get("history") or [])
                           if isinstance(t, dict) and t.get("question") and t.get("answer")]
                for event in answer_events(cfg, question, searcher(), req.get("model"), history):
                    send(event)
            except (BrokenPipeError, ConnectionResetError):
                pass                                # the page was closed
            except Exception as e:
                try:
                    msg = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
                    send({"event": "error", "message": msg[:500]})
                except OSError:
                    pass
            finally:
                lock.release()

    server = ThreadingHTTPServer((host, port), Handler)
    log(f"serve: http://{host}:{port} (health: /health, chat: POST /ask)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

"""A local HTTP service so other apps on this machine (the Codex Sentinel "LPJ RAG" tab) can chat
with the index without importing this package or its dependencies.

  GET  /health  -> {"ok": true, "projects": n, "documents": n, "chunks": n, "built_at": "..."}
                   (counts only, never document content)
  GET  /file?path=<source path as listed in the sources>  -> the original file, inline
  POST /ask     {"question": str, "history": [{"question": str, "answer": str}] | null, "model": str | null}
                (history: the chat's earlier turns, oldest first, so follow-ups are understood)
                -> newline-delimited JSON events: status, sources, delta, done, error
  POST /build   -> starts `python -m lpj_rag all` (new and changed files only); 202 with the build
                   status, or 409 with it when a build is already running
  GET  /build   -> the build status: running, step n/steps and its name, progress done/total,
                   started/finished times, ok, error, the last log lines (file paths, no content)

Binds to 127.0.0.1 by default and refuses any other address unless serve.allow_remote is true.
One question is answered at a time (the models are loaded once and shared). While a build runs,
questions are refused: the build replaces the index files the answers read.
"""

from __future__ import annotations

import gc
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import pandas as pd

from .config import PIPELINE_DIR, paths_for
from .util import log, long_path

LOOPBACK = {"127.0.0.1", "localhost", "::1"}

_LOG_PREFIX = re.compile(r"^\[\s*[\d.]+s\]\s?")            # util.log's "[  12.3s] "
_STEP = re.compile(r"^step (\d+)/(\d+): (.+)$")            # cli.all_
_COUNT = re.compile(r"^\s+(\d+)/(\d+)\b")                  # "  150/412 done", "  32/128", "  100/900 documents"
_SCANNED = re.compile(r"^\s+(\d+) files scanned$")         # extract.run_inventory


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BuildRunner:
    """Runs `python -m lpj_rag all` in a child process (this venv's python) and follows its log.
    `release_index` is called first, under the answer lock, so this process lets go of the SQLite
    file and the models before the build replaces the index; the lock is held until it is done."""

    def __init__(self, cfg: dict, config_path: Path | None, answer_lock: threading.Lock, release_index):
        self.cfg, self.config_path = cfg, config_path
        self.answer_lock, self.release_index = answer_lock, release_index
        self._start_lock = threading.Lock()
        self.log: deque[str] = deque(maxlen=400)
        self.state: dict = {"running": False, "ok": None}

    def status(self, tail: int = 12) -> dict:
        from .cli import BUILD_STEPS

        return {**self.state, "step_names": BUILD_STEPS, "log_tail": list(self.log)[-tail:] if tail else []}

    def start(self) -> bool:
        """False when a build is already running."""
        with self._start_lock:
            if self.state["running"]:
                return False
            self.log.clear()
            self.state = {"running": True, "ok": None, "error": None, "step": 0, "steps": None,
                          "step_name": "Waiting for the current answer to finish", "done": None,
                          "total": None, "errors": 0, "started_at": _now(), "finished_at": None}
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _track(self, line: str) -> None:
        self.log.append(line)
        msg = _LOG_PREFIX.sub("", line)
        if m := _STEP.match(msg):
            self.state.update(step=int(m[1]), steps=int(m[2]), step_name=m[3], done=None, total=None)
        elif m := _COUNT.match(msg):
            self.state.update(done=int(m[1]), total=int(m[2]))
        elif m := _SCANNED.match(msg):
            self.state.update(done=int(m[1]), total=None)
        elif msg.startswith("  error "):
            self.state["errors"] += 1

    def _run(self) -> None:
        log_file = paths_for(self.cfg).reports / "last_build.log"
        cmd = [sys.executable, "-m", "lpj_rag", "all"]
        if self.config_path:
            cmd += ["--config", str(Path(self.config_path).resolve())]
        try:
            with self.answer_lock:
                self.release_index()
                self.state["step_name"] = "Starting"
                env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
                with subprocess.Popen(cmd, cwd=PIPELINE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace", env=env) as proc, \
                        open(log_file, "w", encoding="utf-8") as lf:
                    for line in proc.stdout:
                        lf.write(line)
                        lf.flush()
                        self._track(line.rstrip("\r\n"))
                    code = proc.wait()
                self.release_index()     # anything read during the build (/file) is stale now
            ok = code == 0
            self.state.update(ok=ok, error=None if ok else
                              f"the build stopped (exit code {code}) -- see work/reports/last_build.log")
        except Exception as e:  # noqa: BLE001 -- reported to the tab, never kills the service
            self.state.update(ok=False, error=f"{type(e).__name__}: {e}"[:300])
        finally:
            self.state.update(running=False, finished_at=_now())
            log(f"build: {'finished' if self.state['ok'] else 'failed'}")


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


def run_serve(cfg: dict, host: str | None = None, port: int | None = None,
              config_path: Path | None = None) -> None:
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

    def release_index() -> None:
        """Drop the searcher (its SQLite handle, LanceDB table and models) and the file map, so a
        build can replace the index files; the next question loads everything afresh."""
        s = state.pop("s", None)
        if s is not None:
            s.con.close()
            del s
        state.pop("files", None)
        state.pop("sha", None)
        gc.collect()

    builder = BuildRunner(cfg, config_path, lock, release_index)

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
                # During a build the SQLite file is being replaced: report the build, not the index.
                health = {"ok": False, "error": "the index is being rebuilt"} if builder.state["running"] \
                    else _health(cfg)
                self._json(200, {**health, "build": builder.status(tail=0)})
            elif url.path.rstrip("/") == "/build":
                self._json(200, builder.status())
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
            if self.path.rstrip("/") == "/build":
                started = builder.start()
                self._json(202 if started else 409, builder.status())
                return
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

            if builder.state["running"]:
                send({"event": "error", "message": "The index is being rebuilt -- ask again when the build "
                      "has finished (progress: Build / update index)."})
                return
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

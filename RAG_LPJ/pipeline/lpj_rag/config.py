"""Configuration: config.yaml deep-merged with an optional override file, plus resolved paths."""

from __future__ import annotations

import copy
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = PACKAGE_DIR.parent          # code, config.yaml, .venv, tessdata: never scanned as source
DEFAULT_CONFIG = PIPELINE_DIR / "config.yaml"

# Nothing in this pipeline may reach the network: models come from the local Hugging Face cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path and Path(path).resolve() != DEFAULT_CONFIG:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return cfg


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (DEFAULT_CONFIG.parent / path).resolve()


@dataclass(frozen=True)
class Paths:
    source: Path
    work: Path
    tessdata: Path

    @property
    def extracted(self) -> Path:        # one JSON per unique file (sha256), reused across runs
        return self.work / "extracted"

    @property
    def unpacked(self) -> Path:         # archive contents, one folder per archive
        return self.work / "unpacked"

    @property
    def converted(self) -> Path:        # .doc -> .docx
        return self.work / "converted"

    @property
    def reports(self) -> Path:
        return self.work / "reports"

    @property
    def inventory(self) -> Path:
        return self.work / "inventory.parquet"

    @property
    def documents(self) -> Path:
        return self.work / "documents.parquet"

    @property
    def chunks(self) -> Path:
        return self.work / "chunks.parquet"


def paths_for(cfg: dict) -> Paths:
    p = cfg["paths"]
    paths = Paths(source=_resolve(p["source"]), work=_resolve(p["work"]), tessdata=_resolve(p["tessdata"]))
    for d in (paths.work, paths.extracted, paths.unpacked, paths.converted, paths.reports):
        d.mkdir(parents=True, exist_ok=True)
    return paths


# Where a tool lives when the configured path (config.yaml's are Windows paths) isn't on this machine:
# macOS app bundles that don't put their command on PATH. Anything else is looked up on PATH.
_TOOL_FALLBACKS = {
    "soffice": ["/Applications/LibreOffice.app/Contents/MacOS/soffice"],
    "bsdtar": ["/usr/bin/bsdtar", "/usr/bin/tar"],
}


def tool(cfg: dict, name: str) -> str:
    """The command for `name` (tesseract, soffice, bsdtar): the path in config.yaml when it exists,
    else the one on PATH (Homebrew on macOS, the distro's on Linux), else a known install location.
    Falls back to the configured path, so a missing tool fails with that path in the error."""
    configured = _resolve(cfg["paths"][name])
    if configured.exists():
        return str(configured)
    found = shutil.which(name) or next((p for p in _TOOL_FALLBACKS.get(name, []) if Path(p).exists()), None)
    return found or str(configured)

"""Stage 1-2: inventory the source folder (unpacking archives, hashing, de-duplicating) and extract
text from every unique document: PDF text layer, OCR for scanned pages (Tesseract eng+ara[+heb]),
.docx with headings and tables, legacy .doc via LibreOffice, and spreadsheets as cell grids.

Each unique file's extraction is cached as work/extracted/<sha256>.json, so re-runs only process
new or changed files.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import PIPELINE_DIR, paths_for, tool
from .util import clean_text, log, long_path, rel_posix, sha256_file


# ---------------------------------------------------------------- inventory

def _kind(ext: str, name: str, icfg: dict) -> str:
    low = name.lower()
    if low in icfg["skip_names"] or any(low.startswith(p) for p in icfg["skip_prefixes"]):
        return "skip"
    for kind in ("documents", "images", "archives"):
        if ext in icfg[kind]:
            return kind[:-1]
    return "other"


def _unpack(archive: Path, dest: Path, cfg: dict) -> None:
    if dest.exists() and any(dest.iterdir()):
        return
    dest.mkdir(parents=True, exist_ok=True)
    try:
        if archive.suffix.lower() == ".zip":
            with zipfile.ZipFile(long_path(archive)) as z:
                z.extractall(long_path(dest))   # extractall drops absolute paths and ".." parts
        else:
            subprocess.run([tool(cfg, "bsdtar"), "-xf", long_path(archive), "-C", str(dest)],
                           check=True, capture_output=True, timeout=600)
    except Exception as e:
        log(f"could not unpack {archive.name}: {e}")


def _norm(p: Path | str) -> str:
    import os

    return os.path.normcase(os.path.abspath(str(p)))


def _walk(root: Path, skip_dirs: frozenset[str] = frozenset(), skip_names: frozenset[str] = frozenset()):
    """Every file below root. Folders whose full path is in skip_dirs (normalised with _norm) or whose
    name is in skip_names (lower case) are not entered."""
    # os.walk via the long-path form so deep folders are not silently skipped
    import os

    base = long_path(root)
    for dp, dn, fn in os.walk(base):
        here = Path(dp.replace("\\\\?\\", "", 1))
        dn[:] = [d for d in dn if d.lower() not in skip_names and _norm(here / d) not in skip_dirs]
        for f in fn:
            yield here / f


def run_inventory(cfg: dict) -> pd.DataFrame:
    paths = paths_for(cfg)
    icfg = cfg["inventory"]
    rows = []

    def add(real: Path, display: str, archive: str | None):
        ext = real.suffix.lower().lstrip(".")
        kind = _kind(ext, real.name, icfg)
        st = Path(long_path(real)).stat()
        if len(rows) % 250 == 249:
            log(f"  {len(rows) + 1} files scanned")
        rows.append({
            "path": display, "real_path": str(real), "name": real.name, "ext": ext, "kind": kind,
            "bytes": st.st_size, "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            "from_archive": archive,
            "sha256": sha256_file(real) if kind in ("document", "image", "archive") else None,
        })
        if kind == "archive":
            dest = paths.unpacked / rows[-1]["sha256"][:16]
            _unpack(real, dest, cfg)
            for inner in _walk(dest):
                add(inner, f"{display}!/{rel_posix(inner, dest)}", display)

    # The pipeline's own folders are never documents, whatever the config says: its code, venv and
    # tessdata, and work/ (extraction cache, unpacked archives, index). The source is usually RAG_LPJ
    # itself, which holds both of them beside the archive folders.
    system_dirs = frozenset({_norm(PIPELINE_DIR), _norm(paths.work)})
    skip_names = frozenset(n.lower() for n in icfg.get("skip_dirs") or [])
    for f in sorted(_walk(paths.source, system_dirs, skip_names)):
        add(f, rel_posix(f, paths.source), None)

    df = pd.DataFrame(rows)
    # Canonical copy of each duplicate group: prefer a path without OLD, then the shortest path.
    df["is_old_path"] = df["path"].str.contains(r"(?i)(?:^|/)old[ _]|old files|old projects", regex=True)
    df = df.sort_values(["sha256", "is_old_path", "path"], key=lambda s: s.str.len() if s.name == "path" else s)
    df["is_canonical"] = ~df.duplicated("sha256") | df["sha256"].isna()
    df = df.sort_values("path").reset_index(drop=True)
    df.to_parquet(paths.inventory, index=False)
    by_kind = df["kind"].value_counts().to_dict()
    dups = int((~df["is_canonical"]).sum())
    log(f"inventory: {len(df)} files {by_kind}; {dups} duplicate copies -> {paths.inventory}")
    return df


# ---------------------------------------------------------------- OCR

def _ocr_langs(cfg: dict, display_path: str) -> str:
    ocfg = cfg["extract"]["ocr"]
    langs = ocfg["languages"].split("+")
    for pattern, extra in (ocfg.get("extra_languages_by_path") or {}).items():
        if re.search(pattern, display_path, re.I):
            langs += [x for x in extra.split("+") if x not in langs]
    return "+".join(langs)


def _ocr_image(img, cfg: dict, langs: str) -> tuple[str, float]:
    """One Tesseract run writing both the text and the TSV (for word confidences)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        src, base = Path(tmp) / "page.png", Path(tmp) / "out"
        img.save(src)
        subprocess.run([tool(cfg, "tesseract"), str(src), str(base), "-l", langs,
                        "--tessdata-dir", str(paths_for(cfg).tessdata), "--psm", str(cfg["extract"]["ocr"]["psm"]),
                        "txt", "tsv"], check=True, capture_output=True, timeout=600)
        txt = (base.with_suffix(".txt")).read_text(encoding="utf-8", errors="replace")
        tsv = (base.with_suffix(".tsv")).read_text(encoding="utf-8", errors="replace")
    confs = []
    for line in tsv.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) == 12 and parts[11].strip():
            try:
                c = float(parts[10])
            except ValueError:
                continue
            if c >= 0:
                confs.append(c)
    return clean_text(txt), (sum(confs) / len(confs) if confs else 0.0)


# ---------------------------------------------------------------- per-format extractors

def _pdf(real: Path, cfg: dict, display: str) -> dict:
    import pymupdf
    from PIL import Image

    doc = pymupdf.open(long_path(real))
    pages, langs = [], _ocr_langs(cfg, display)
    for i, page in enumerate(doc):
        # content-stream order keeps letterhead columns apart (sort=True interleaves them line by line)
        text = clean_text(page.get_text("text"))
        if len(text) >= cfg["extract"]["min_text_chars_per_page"]:
            pages.append({"page": i + 1, "text": text, "method": "text_layer", "ocr_conf": None})
            continue
        pix = page.get_pixmap(dpi=cfg["extract"]["ocr"]["dpi"])
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        ocr, conf = _ocr_image(img, cfg, langs)
        # keep whichever is longer: some "empty" pages hold a few real characters
        if len(ocr) > len(text):
            pages.append({"page": i + 1, "text": ocr, "method": "ocr", "ocr_conf": round(conf, 1), "ocr_langs": langs})
        else:
            pages.append({"page": i + 1, "text": text, "method": "text_layer", "ocr_conf": None})
    return {"pages": pages}


def _md_table(rows: list[list[str]]) -> str:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    esc = [[c.replace("|", "/").replace("\n", " ").strip() for c in r] for r in rows]
    out = ["| " + " | ".join(esc[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in esc[1:]]
    return "\n".join(out)


def _docx(real: Path) -> dict:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(long_path(real))
    parts = []
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, d)
            t = p.text.strip()
            if not t:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith("heading") or style == "title":
                level = re.findall(r"\d", style)
                parts.append("#" * (min(int(level[0]), 3) + 1 if level else 1) + " " + t)
            else:
                parts.append(t)
        elif tag == "tbl":
            table = Table(el, d)
            rows = []
            for r in table.rows:
                cells, last = [], None
                for c in r.cells:            # merged cells repeat: keep one copy
                    if c._tc is last:
                        continue
                    last = c._tc
                    cells.append(c.text.strip())
                rows.append(cells)
            parts.append(_md_table(rows))
    return {"pages": [{"page": 1, "text": clean_text("\n\n".join(parts)), "method": "docx", "ocr_conf": None}]}


def _doc(real: Path, cfg: dict, sha: str) -> dict:
    out_dir = paths_for(cfg).converted
    target = out_dir / f"{sha[:16]}.docx"
    if not target.exists():
        tmp = out_dir / f"{sha[:16]}.doc"          # short name: soffice dislikes very long paths
        shutil.copyfile(long_path(real), tmp)
        subprocess.run([tool(cfg, "soffice"), "--headless", "--convert-to", "docx", "--outdir", str(out_dir), str(tmp)],
                       check=True, capture_output=True, timeout=300)
        tmp.unlink(missing_ok=True)
    res = _docx(target)
    res["pages"][0]["method"] = "doc_converted"
    return res


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v):,}"
    if isinstance(v, datetime):
        return v.date().isoformat()
    return str(v).strip()


def _xlsx(real: Path) -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(long_path(real), read_only=True, data_only=True)
    sheets, pages = [], []
    for ws in wb.worksheets:
        rows = [[_cell(v) for v in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(r)]
        if not rows:
            continue
        width = max(max((i + 1 for i, c in enumerate(r) if c), default=0) for r in rows)
        keep = [i for i in range(width) if any(i < len(r) and r[i] for r in rows)]
        rows = [[r[i] if i < len(r) else "" for i in keep] for r in rows]
        sheets.append({"sheet": ws.title, "rows": rows})
        pages.append({"page": len(pages) + 1, "sheet": ws.title, "text": f"## Sheet: {ws.title}\n\n" + _md_table(rows),
                      "method": "xlsx", "ocr_conf": None})
    return {"pages": pages, "sheets": sheets}


def _image(real: Path, cfg: dict, display: str) -> dict:
    from PIL import Image

    img = Image.open(long_path(real))
    img.load()
    text, conf = _ocr_image(img.convert("RGB"), cfg, _ocr_langs(cfg, display))
    return {"pages": [{"page": 1, "text": text, "method": "ocr", "ocr_conf": round(conf, 1)}]}


def extract_one(cfg: dict, real_path: str, display: str, ext: str, sha: str) -> dict:
    real = Path(real_path)
    try:
        if ext == "pdf":
            res = _pdf(real, cfg, display)
        elif ext == "docx":
            res = _docx(real)
        elif ext == "doc":
            res = _doc(real, cfg, sha)
        elif ext in ("xlsx", "xlsm"):
            res = _xlsx(real)
        elif ext == "txt":
            res = {"pages": [{"page": 1, "text": clean_text(Path(long_path(real)).read_text(errors="replace")),
                              "method": "txt", "ocr_conf": None}]}
        else:
            res = _image(real, cfg, display)
        res["error"] = None
    except Exception as e:  # one bad file must not stop the run
        res = {"pages": [], "error": f"{type(e).__name__}: {e}"[:300]}
    res.update({"sha256": sha, "source_path": display, "ext": ext})
    (paths_for(cfg).extracted / f"{sha}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def _wants_ocr_image(row, cfg: dict) -> bool:
    ecfg = cfg["extract"]
    return bool(ecfg["ocr_images"] or re.search(ecfg["ocr_images_matching"], row.path, re.I))


def run_extract(cfg: dict, force: bool = False) -> None:
    paths = paths_for(cfg)
    inv = pd.read_parquet(paths.inventory)
    todo = []
    for row in inv[inv["is_canonical"]].itertuples():
        if row.kind == "document" or (row.kind == "image" and _wants_ocr_image(row, cfg)):
            if force or not (paths.extracted / f"{row.sha256}.json").exists():
                todo.append(row)
    log(f"extract: {len(todo)} files to process ({cfg['extract']['workers']} workers)")
    errors = 0
    with ProcessPoolExecutor(max_workers=cfg["extract"]["workers"]) as pool:
        futs = {pool.submit(extract_one, cfg, r.real_path, r.path, r.ext, r.sha256): r for r in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res["error"]:
                errors += 1
                log(f"  error {res['source_path']}: {res['error']}")
            if n % 25 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)} done")
    log(f"extract: finished, {errors} errors")

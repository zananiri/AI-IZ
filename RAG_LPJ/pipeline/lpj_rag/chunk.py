"""Stage 4: chunks, chosen by document type and size.

- one "project card" per project (identity, money, stage, document list, short summary)
- a short document (<= whole_doc_max_tokens) is one chunk: invoices, letters, receipts, forms
- a long document is split at its headings / form questions into 300-550 token chunks, overlap ~60,
  never across a section (small neighbouring sections are merged)
- a spreadsheet sheet gives one summary chunk plus table chunks of <= table_rows_per_chunk rows,
  each repeating the header row

Every chunk carries a context header ([Project ...] [Document ...] [Section ...]) that is embedded
and indexed with its text, and the metadata columns used as filters.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from .config import paths_for
from .refs import ref_tokens
from .util import log

DOC_TYPE_LABEL = {
    "application_form": "ACN application form", "project_description": "Project description",
    "budget": "Budget", "endorsement_letter": "Endorsement letter (LPJ)", "acn_approval_letter": "ACN approval letter",
    "project_agreement": "Project agreement", "ack_of_receipt": "Acknowledgement of receipt",
    "quotation": "Quotation", "proforma_invoice": "Proforma invoice", "invoice": "Invoice", "receipt": "Receipt",
    "bank_document": "Bank document", "narrative_report": "Narrative/final report",
    "financial_report": "Financial report", "feasibility_study": "Feasibility study", "plans_drawings": "Plans",
    "correspondence": "Correspondence", "thank_you_letter": "Thank-you letter", "timeline": "Timeline",
    "registration_id": "Registration/ID document", "expense_document": "Expense supporting document",
    "photos": "Photos", "other": "Document",
}


# ---------------------------------------------------------------- token counting

class Tokens:
    def __init__(self, name: str):
        self.tok = None
        if name != "regex":
            try:
                from transformers import AutoTokenizer

                self.tok = AutoTokenizer.from_pretrained(name)
            except Exception as e:
                log(f"tokenizer {name} unavailable ({e}); using the regex word counter")

    def count(self, text: str) -> int:
        if self.tok is not None:
            return len(self.tok(text, add_special_tokens=False)["input_ids"])
        return int(len(re.findall(r"\w+|[^\w\s]", text)) * 1.3)


# ---------------------------------------------------------------- headers

def _v(x) -> str | None:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    return str(x)


def project_header(p: dict) -> str:
    bits = [p["title"]]
    if p.get("acn_ref"):
        bits.append(f"ACN {p['acn_ref']}")
    if p.get("ga_ref"):
        bits.append(p["ga_ref"])
    for k in ("country",):
        if p.get(k):
            bits.append(p[k])
    if len(p.get("entities") or []):
        bits.append(p["entities"][0])
    if p.get("funding_year") and not pd.isna(p["funding_year"]):
        bits.append(str(int(p["funding_year"])))
    return "[Project: " + " | ".join(bits) + "]"


def doc_header(d: dict, section: str | None = None, pages: tuple[int, int] | None = None) -> str:
    bits = [DOC_TYPE_LABEL.get(d["doc_type"], d["doc_type"]), d["file_name"]]
    if d.get("doc_date"):
        bits.append(d["doc_date"])
    if d.get("version") not in (None, "current"):
        bits.append(f"version: {d['version']}")
    if pages and d.get("pages", 0) > 1:
        bits.append(f"p.{pages[0]}" + (f"-{pages[1]}" if pages[1] != pages[0] else ""))
    out = "[Document: " + " | ".join(bits) + "]"
    if section:
        out += f" [Section: {section[:90]}]"
    return out


# ---------------------------------------------------------------- splitting

_NUMBERED = re.compile(r"^(\d+(\.\d+)*[.)]?|[A-H][.)]|[IVX]+\.)\s+\S")


def is_heading(par: str) -> bool:
    s = par.strip()
    if s.startswith("#"):
        return True
    if "\n" in s or len(s) > 90 or len(s.split()) > 12 or s.startswith("|"):
        return False
    if s.endswith((".", ",", ";")) and not _NUMBERED.match(s):
        return False
    if s.endswith(("?", ":")):
        return True                               # form questions / field labels keep their answers
    if _NUMBERED.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8 and len(letters) > 3:
        return True
    words = [w for w in re.findall(r"[A-Za-z][\w'’-]*", s)]
    small = {"and", "of", "the", "for", "in", "to", "a", "on", "with", "by", "at", "&"}
    return len(words) >= 1 and all(w[0].isupper() or w.lower() in small for w in words) and len(s) < 70


def _paragraphs(pages: list[dict]) -> list[tuple[str, int]]:
    out = []
    for p in pages:
        for par in re.split(r"\n\s*\n", p["text"]):
            par = par.strip()
            if not par:
                continue
            # single-newline text (OCR, PDFs) still has heading lines: break them out
            lines = par.split("\n")
            buf = []
            for ln in lines:
                if is_heading(ln) and len(lines) > 1:
                    if buf:
                        out.append(("\n".join(buf), p["page"]))
                        buf = []
                    out.append((ln, p["page"]))
                else:
                    buf.append(ln)
            if buf:
                out.append(("\n".join(buf), p["page"]))
    return out


def sections(pages: list[dict]) -> list[dict]:
    secs: list[dict] = []
    cur = {"title": None, "pars": [], "pages": []}
    for par, page in _paragraphs(pages):
        if is_heading(par) and not par.startswith("|"):
            if cur["pars"] or cur["title"]:
                secs.append(cur)
            cur = {"title": par.lstrip("# ").strip(), "pars": [], "pages": [page]}
        else:
            cur["pars"].append(par)
            cur["pages"].append(page)
    if cur["pars"] or cur["title"]:
        secs.append(cur)
    return secs


def _split_long(text: str, tk: Tokens, max_tokens: int) -> list[str]:
    """A paragraph longer than max_tokens: split at sentences, then hard-wrap by words."""
    sents = re.split(r"(?<=[.!?؟])\s+", text)
    out, buf = [], ""
    for s in sents:
        if tk.count(s) > max_tokens:
            words = s.split()
            step = max(20, int(len(words) * max_tokens / max(tk.count(s), 1)))
            for i in range(0, len(words), step):
                out.append(" ".join(words[i:i + step]))
            continue
        if buf and tk.count(buf + " " + s) > max_tokens:
            out.append(buf)
            buf = s
        else:
            buf = (buf + " " + s).strip()
    if buf:
        out.append(buf)
    return out


def pack(secs: list[dict], tk: Tokens, target: int, max_tokens: int, overlap: int) -> list[dict]:
    """Section-bounded windows. Returns [{title, text, page_start, page_end}]."""
    pieces = []
    for s in secs:
        body_pars = []
        for par in s["pars"]:
            body_pars += [par] if tk.count(par) <= max_tokens else _split_long(par, tk, max_tokens)
        title = s["title"]
        head = (title + "\n") if title else ""
        total = tk.count(head + "\n\n".join(body_pars))
        pages = s["pages"] or [1]
        if total <= max_tokens:
            pieces.append({"title": title, "text": (head + "\n\n".join(body_pars)).strip(), "tokens": total,
                           "page_start": min(pages), "page_end": max(pages)})
            continue
        buf, buf_tok = [], 0
        for par in body_pars:
            n = tk.count(par)
            if buf and buf_tok + n > target:
                pieces.append({"title": title, "text": (head + "\n\n".join(buf)).strip(), "tokens": buf_tok,
                               "page_start": min(pages), "page_end": max(pages)})
                # overlap: carry the tail paragraph(s) up to `overlap` tokens
                carry, ctok = [], 0
                for prev in reversed(buf):
                    t = tk.count(prev)
                    if ctok + t > overlap:
                        break
                    carry.insert(0, prev)
                    ctok += t
                buf, buf_tok = carry, ctok
            buf.append(par)
            buf_tok += n
        if buf:
            pieces.append({"title": title, "text": (head + "\n\n".join(buf)).strip(), "tokens": buf_tok,
                           "page_start": min(pages), "page_end": max(pages)})
    # merge small neighbours (a heading with two lines under it is not worth its own chunk)
    merged: list[dict] = []
    for p in pieces:
        if merged and merged[-1]["tokens"] + p["tokens"] <= target and (
                merged[-1]["tokens"] < target // 3 or p["tokens"] < target // 3):
            m = merged[-1]
            m["text"] += "\n\n" + p["text"]
            m["tokens"] += p["tokens"]
            m["page_end"] = max(m["page_end"], p["page_end"])
            if p["title"] and m["title"] and p["title"] not in m["title"]:
                m["title"] = (m["title"] + " / " + p["title"])[:120]
            m["title"] = m["title"] or p["title"]
        else:
            merged.append(dict(p))
    return merged


def table_chunks(rows: list[list[str]], rows_per_chunk: int, tk: Tokens, max_tokens: int) -> list[tuple[str, int, int]]:
    """Row windows of at most rows_per_chunk rows and max_tokens tokens, each repeating the header row."""
    from .extract import _md_table

    header_idx = 0
    for i, r in enumerate(rows[:15]):
        if sum(1 for c in r if c) >= max(3, len(r) // 2) and any("total" in c.lower() or "budget line" in c.lower()
                                                                 for c in r):
            header_idx = i
            break
    preamble, header, body = rows[:header_idx], rows[header_idx], rows[header_idx + 1:]
    pre = ("\n".join(" ".join(c for c in r if c) for r in preamble) + "\n\n") if preamble else ""
    budget = max_tokens - tk.count(pre + _md_table([header, header]))
    out, part, used, start = [], [], 0, 0
    for i, r in enumerate(body):
        n = tk.count(" | ".join(r)) + len(r)
        if part and (len(part) >= rows_per_chunk or used + n > budget):
            out.append((pre + _md_table([header] + part), header_idx + 1 + start, header_idx + start + len(part)))
            part, used, start = [], 0, i
        part.append(r)
        used += n
    if part or not out:
        out.append((pre + _md_table([header] + part), header_idx + 1 + start, header_idx + start + len(part)))
    return out


# ---------------------------------------------------------------- project cards

def project_card(p: dict, docs: pd.DataFrame, summary: str | None) -> str:
    def money(v, cur=""):
        return f"{v:,.0f} {cur}".strip() if v is not None and not pd.isna(v) else "unknown"

    lines = [f"Project card: {p['title']}"]
    refs = []
    if p.get("acn_ref"):
        refs.append(f"ACN project number {p['acn_ref']}")
    others = [r for r in (p.get("acn_refs_all") or []) if r != p.get("acn_ref")]
    if others:
        refs.append("other ACN numbers mentioned: " + ", ".join(others[:4]))
    if p.get("ga_ref"):
        refs.append(f"LPJ grant number {p['ga_ref']}")
    if refs:
        lines.append("References: " + "; ".join(refs))
    if p.get("package_item"):
        lines.append(f"Package item: {p['package_item']}")
    year = int(p["funding_year"]) if p.get("funding_year") and not pd.isna(p["funding_year"]) else "unknown"
    lines.append(f"Country: {p.get('country') or 'unknown'}; implementing entity: "
                 f"{', '.join(p.get('entities') or []) or 'unknown'}")
    donor = p.get("donor") or "unknown"
    lines.append(f"Donor: {donor}")
    mentioned = p.get("funders_mentioned") or []
    if mentioned:
        lines.append("Other funders named in its documents (role not checked): " + ", ".join(mentioned))
    lines.append(f"Category: {p.get('category') or 'unknown'}; funding year: {year}; stage: {p['stage']}")
    lines.append(f"Budget (latest spreadsheet): total {money(p.get('budget_total_local'), p.get('budget_currency') or '')}"
                 f"; total in EUR {money(p.get('budget_total_eur'))}; requested from the donor "
                 f"{money(p.get('amount_requested_acn'))}")
    lines.append(f"Amount granted (from approval letter/acknowledgement): {money(p.get('amount_approved_eur'), 'EUR')}")
    if p.get("first_doc_date"):
        lines.append(f"Document dates: {p['first_doc_date']} to {p['last_doc_date']}")
    lines.append("Folder: " + "; ".join(p["folders"]))
    if summary:
        lines.append("Summary (from the project description): " + summary)
    lines.append(f"Documents ({len(docs)}), photos: {p.get('n_photos', 0)}:")
    order = list(DOC_TYPE_LABEL)
    for d in sorted(docs.to_dict("records"), key=lambda d: (order.index(d["doc_type"]) if d["doc_type"] in order
                                                            else 99, d["file_name"]))[:45]:
        extra = []
        if d.get("doc_date"):
            extra.append(d["doc_date"])
        if d.get("amount_total") and not pd.isna(d["amount_total"]):
            extra.append(f"total {d['amount_total']:,.2f} {d.get('currency') or ''}".strip())
        if d.get("version") not in (None, "current"):
            extra.append(d["version"])
        lines.append(f"- {DOC_TYPE_LABEL.get(d['doc_type'], d['doc_type'])}: {d['file_name']}"
                     + (f" ({'; '.join(extra)})" if extra else ""))
    if len(docs) > 45:
        lines.append(f"- … and {len(docs) - 45} more")
    return "\n".join(lines)


def _summary(paths, docs: pd.DataFrame, chars: int = 700) -> str | None:
    for t in ("project_description", "application_form", "narrative_report", "endorsement_letter"):
        g = docs[(docs["doc_type"] == t) & docs["is_latest"]]
        for r in g.itertuples():
            f = paths.extracted / f"{r.sha256}.json"
            if f.exists():
                text = " ".join(p["text"] for p in json.loads(f.read_text(encoding="utf-8"))["pages"])
                text = re.sub(r"\s+", " ", text).strip()
                if len(text) > 200:
                    return text[:chars] + "…"
    return None


# ---------------------------------------------------------------- run

META_COLS = ["project_key", "project_title", "country", "category", "funding_year", "doc_id", "doc_type", "doc_date",
             "language", "version", "is_latest", "source_path", "file_name", "extraction_method", "ocr_conf",
             "currency", "amount_total", "vendor"]


def run_chunk(cfg: dict) -> None:
    paths = paths_for(cfg)
    ccfg = cfg["chunk"]
    tk = Tokens(ccfg["tokenizer"])
    docs = pd.read_parquet(paths.documents)
    docs = docs.astype(object).where(docs.notna(), None)        # NaN -> None (NaN is truthy)
    projects = pd.read_parquet(paths.work / "projects.parquet")
    projects = projects.astype(object).where(projects.notna(), None)
    # parquet returns list columns as numpy arrays
    pmap = {r["project_key"]: {k: (list(v) if hasattr(v, "tolist") and not isinstance(v, str) else v)
                               for k, v in r.items()} for r in projects.to_dict("records")}
    chunks = []

    def emit(base: dict, kind: str, text: str, header: str, section=None, page_start=1, page_end=1, extra_refs=""):
        text = text.strip()
        if not text:
            return
        p = pmap.get(base.get("project_key"), {})
        chunks.append({
            "chunk_id": "",   # set below: <doc_id>:<n>
            "chunk_type": kind, "section_title": section, "page_start": page_start, "page_end": page_end,
            "text": text, "context_header": header, "embed_text": header + "\n" + text,
            "n_tokens": tk.count(header + "\n" + text),
            "acn_ref": p.get("acn_ref"), "ga_ref": p.get("ga_ref"),
            "entities": ", ".join(p.get("entities") or []), "stage": p.get("stage"),
            "ref_tokens": (p.get("ref_tokens") or "") + " " + extra_refs,
            **{c: base.get(c) for c in META_COLS},
        })

    for key, p in pmap.items():
        g = docs[docs["project_key"] == key]
        card = project_card(p, g, _summary(paths, g))
        base = {"project_key": key, "project_title": p["title"], "country": p.get("country"),
                "category": p.get("category"), "funding_year": p.get("funding_year"), "doc_id": f"card-{key}",
                "doc_type": "project_card", "language": "en", "version": "current", "is_latest": True,
                "source_path": "; ".join(p["folders"]), "file_name": "(project card)",
                "extraction_method": "derived"}
        emit(base, "project_card", card, project_header(p))

    for n, d in enumerate(docs.to_dict("records"), 1):
        if n % 100 == 0 or n == len(docs):
            log(f"  {n}/{len(docs)} documents")
        f = paths.extracted / f"{d['sha256']}.json"
        if not f.exists():
            continue
        ex = json.loads(f.read_text(encoding="utf-8"))
        if not ex["pages"]:
            continue
        p = pmap.get(d["project_key"], {})
        ph = project_header(p) if p else ""
        drefs = ref_tokens(list(d["acn_refs"]), list(d["ga_refs"]))
        if ex.get("sheets"):
            for sheet in ex["sheets"]:
                rows = sheet["rows"]
                full = next(pg["text"] for pg in ex["pages"] if pg.get("sheet") == sheet["sheet"])
                hdr = ph + " " + doc_header(d, f"Sheet: {sheet['sheet']}")
                if tk.count(full) <= ccfg["whole_doc_max_tokens"]:
                    emit(d, "sheet", full, hdr, f"Sheet: {sheet['sheet']}", extra_refs=drefs)
                    continue
                emit(d, "sheet_summary", _sheet_summary(sheet), hdr, f"Sheet: {sheet['sheet']} (summary)",
                     extra_refs=drefs)
                for text, r0, r1 in table_chunks(rows, ccfg["table_rows_per_chunk"], tk, ccfg["max_tokens"]):
                    emit(d, "table", text, hdr + f" [Rows {r0}-{r1}]", f"Sheet: {sheet['sheet']}", r0, r1,
                         extra_refs=drefs)
            continue
        pages = ex["pages"]
        full = "\n\n".join((f"[page {pg['page']}]\n" if len(pages) > 1 else "") + pg["text"] for pg in pages)
        if len(full) > ccfg["max_text_chars"]:
            full = full[: ccfg["max_text_chars"]] + "\n[… truncated]"
            pages = [{"page": 1, "text": full}]
        if tk.count(full) <= ccfg["whole_doc_max_tokens"]:
            emit(d, "document", full, ph + " " + doc_header(d, pages=(1, len(pages))), None, 1, len(pages),
                 extra_refs=drefs)
            continue
        for piece in pack(sections(pages), tk, ccfg["target_tokens"], ccfg["max_tokens"], ccfg["overlap_tokens"]):
            emit(d, "section", piece["text"],
                 ph + " " + doc_header(d, piece["title"], (piece["page_start"], piece["page_end"])),
                 piece["title"], piece["page_start"], piece["page_end"], extra_refs=drefs)

    cdf = pd.DataFrame(chunks)
    cdf["chunk_id"] = cdf["doc_id"] + ":" + cdf.groupby("doc_id").cumcount().astype(str)
    cdf.to_parquet(paths.chunks, index=False)
    stats = cdf.groupby("chunk_type")["n_tokens"].describe()[["count", "mean", "max"]].round(0)
    log(f"chunk: {len(cdf)} chunks -> {paths.chunks}\n{stats}")


def _sheet_summary(sheet: dict) -> str:
    from .build import parse_budget_sheet

    rows = sheet["rows"]
    lines, facts = parse_budget_sheet(rows)
    title = " ".join(c for c in (rows[1] if len(rows) > 1 else rows[0]) if c)[:150]
    out = [f"Spreadsheet sheet '{sheet['sheet']}': {len(rows)} rows. {title}"]
    if facts.get("currency"):
        out.append(f"Currency: {facts['currency']}" + (f"; exchange rate {facts['exchange_rate']}"
                                                         if facts.get("exchange_rate") else ""))
    if lines:
        totals = [b for b in lines if b["is_total"]]
        for t in totals[:4]:
            vals = ", ".join(f"{k} {t[k]:,.2f}" for k in ("total_local", "total_eur", "requested_acn",
                                                           "lpj_contribution") if t.get(k))
            out.append(f"{t['line']}: {vals}")
        items = [b for b in lines if not b["is_total"]]
        out.append("Budget lines: " + "; ".join(
            f"{b['line'][:60]}" + (f" ({b['total_local'] or b['total_eur']:,.0f})" if (b['total_local'] or b['total_eur'])
                                   else "") for b in items[:30]))
    else:
        out.append("First column: " + "; ".join(r[0][:50] for r in rows[:40] if r and r[0]))
    return "\n".join(out)

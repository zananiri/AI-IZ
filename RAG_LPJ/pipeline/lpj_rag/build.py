"""Stage 3: the project registry, per-document metadata, and parsed budget tables.

Outputs (work/):
  documents.parquet     one row per unique extracted document, with its metadata
  projects.parquet      one row per project (the "project card" source)
  budget_lines.parquet  budget spreadsheet rows in a fixed schema (for exact numbers / SQL)
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pandas as pd

from .config import paths_for
from .refs import (detect_currency, find_date, grant_amount, parse_amount, ref_tokens, refs_in_path,
                   refs_in_text, total_amount)
from .util import detect_language, log

YEAR_DIR = re.compile(r"^(19|20)\d{2}$")


# ---------------------------------------------------------------- projects from paths

def _segments(path: str) -> list[str]:
    """Folder segments of a path; an archive member counts as being inside the archive's folder."""
    outer = path.split("!/", 1)[0]
    return outer.split("/")[:-1]


def project_of(path: str, cfg: dict) -> tuple[str, str, list[str]]:
    """(project folder path, project folder name, grouping segments above it)."""
    for prefix, title in (cfg["projects"].get("aliases") or {}).items():
        if path.startswith(prefix):
            return prefix, title, []
    grouping = {g.lower() for g in cfg["projects"]["grouping_folders"]}
    top_is_collection = cfg["projects"].get("top_level_is_collection", True)
    segs, above = _segments(path), []
    for i, s in enumerate(segs):
        # The source is RAG_LPJ, so the first segment is a collection ("14. ACN pastoral projects")
        # that holds projects rather than being one.
        if (i == 0 and top_is_collection) or YEAR_DIR.match(s) or s.strip().lower() in grouping:
            above.append(s)
            continue
        return "/".join(segs[: i + 1]), s, above
    return "/".join(segs) or "(root)", (" / ".join(segs) + " (general)") if segs else "(root files)", above


def _clean_title(folder: str) -> str:
    t = re.sub(r"\bGA[ _\-]?\d{3,4}[ _/\-]\d{2}\b", " ", folder, flags=re.I)
    t = re.sub(r"(?<![\d.,/])(1\d|2\d)[ _/.\-]?0{1,2}\d{3,4}(?!\d)", " ", t)
    t = re.sub(r"^\s*\d+(\.\d+)?\s+", "", t)          # package item numbers like "3.1 "
    t = re.sub(r"\s*[-–_]\s*$|^\s*[-–_]\s*", "", t.strip())
    return re.sub(r"\s+", " ", t).strip(" -–_") or folder


def _package_item(folder: str) -> str | None:
    m = re.match(r"^\s*(\d+\.\d+)\s", folder)
    return m[1] if m else None


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:80]


def _keyword_hits(text: str, table: dict[str, list[str]]) -> Counter:
    low = text.lower()
    hits = Counter()
    for label, words in table.items():
        for w in words:
            # keywords are stems ("restor" matches "restoring"); short ones ("car", "bus") must be whole words
            tail = r"(?![a-z])" if len(w) <= 4 else ""
            n = len(re.findall(r"(?<![a-z])" + re.escape(w.lower()) + tail, low))
            if n:
                hits[label] += n
    return hits


# Words around a donor's name in a collection folder's name ("14. ACN pastoral projects").
_FOLDER_FILLER = {"project", "projects", "pastoral", "grant", "grants", "programme", "programmes", "program",
                  "programs", "files", "archive", "documents", "funded", "funding", "by", "of", "for", "from",
                  "the", "and", "&", "-", "–"}


def donor_from_folder(top: str) -> str | None:
    """A donor name read from a collection folder's name, for folders no donors.by_collection line
    matches: "15. Missio projects" -> "Missio", "16. Renovabis (REN)" -> "REN (Renovabis)",
    "Projects funded by Porticus" -> "Porticus". None when nothing but filler is left."""
    if top.startswith("("):                       # "(root)": files lying directly in RAG_LPJ
        return None
    name = re.sub(r"^\s*\d+(\.\d+)*[.)]?\s+", "", top).strip()
    m = re.search(r"\(([^()]+)\)\s*$", name)
    short = m[1].strip() if m else None
    words = (name[: m.start()] if m else name).split()
    while words and words[0].lower() in _FOLDER_FILLER:
        words.pop(0)
    while words and words[-1].lower() in _FOLDER_FILLER:
        words.pop()
    full = " ".join(words)
    if short and full:
        return f"{short} ({full})"
    return short or full or None


def donor_of(folders: list[str], dcfg: dict) -> str | None:
    """The donor named by the project's top-level collection folder ("13. Friends of the Holy Land (FHL)"):
    the first donors.by_collection pattern that matches it, else the name read from the folder."""
    for folder in folders:
        top = folder.split("/", 1)[0]
        for pattern, donor in (dcfg.get("by_collection") or {}).items():
            if re.search(pattern, top.lower()):
                return donor
    return donor_from_folder(folders[0].split("/", 1)[0]) if folders else None


def with_folder_donors(dcfg: dict, folders: list[str]) -> tuple[dict, list[str]]:
    """donors config with the donors read from folder names added to `mentioned` (so other projects'
    documents naming them are found too), and those donors' names."""
    patterns = list(dcfg.get("by_collection") or {})
    tops = {f.split("/", 1)[0] for f in folders}
    derived = sorted({d for t in tops if not any(re.search(p, t.lower()) for p in patterns)
                      and (d := donor_from_folder(t))})
    mentioned = dict(dcfg.get("mentioned") or {})
    for donor in derived:
        if donor not in mentioned:
            m = re.match(r"^(.*?) \((.*)\)$", donor)
            mentioned[donor] = [w for w in (m.groups() if m else (donor,)) if len(w) >= 3]
    return {**dcfg, "mentioned": mentioned}, derived


def funders_mentioned(text: str, dcfg: dict, exclude: str | None = None) -> list[str]:
    """Funders from donors.mentioned named in the text, most often first, leaving out the project's
    own donor (`exclude`, also when it holds the funder's name: "REN (Renovabis)" and "Renovabis").
    Whole words only, so "missio" does not match "mission"."""
    low = text.lower()
    hits = Counter()
    for funder, words in (dcfg.get("mentioned") or {}).items():
        if exclude and funder.lower() in exclude.lower():
            continue
        n = sum(len(re.findall(r"(?<![a-z])" + re.escape(w.lower()) + r"(?![a-z])", low)) for w in words)
        if n:
            hits[funder] = n
    return [f for f, _ in hits.most_common()]


def _project_full_text(paths, g: pd.DataFrame) -> str:
    out = []
    for sha in g["sha256"].dropna().unique():
        f = paths.extracted / f"{sha}.json"
        if f.exists():
            out.append(" ".join(p["text"] for p in json.loads(f.read_text(encoding="utf-8"))["pages"]))
    return " ".join(out)


# ---------------------------------------------------------------- document metadata

def classify_doc_type(name: str, folder: str, text: str, rules: list) -> str:
    low_name, head = name.lower(), text[:1500].lower()
    for doc_type, rule in rules:
        if rule.get("name") and re.search(rule["name"], low_name):
            return doc_type
    for doc_type, rule in rules:
        if rule.get("text") and re.search(rule["text"], head):
            return doc_type
    low_folder = folder.lower()
    for doc_type, rule in rules:
        if rule.get("name") and re.search(rule["name"], low_folder.rsplit("/", 1)[-1]):
            return doc_type
    if re.search(r"supporting|expenses|fuel|invoices|stationary|printted|printed|transportation|accomodation|"
                 r"accommodation|alimentary|entrance|financial docs", low_folder):
        return "expense_document"
    return "other"


def _version(path: str, markers: dict) -> str:
    low = path.lower()
    for version, pattern in markers.items():
        if re.search(pattern, low):
            return version
    return "current"


def _sender(head: str) -> str | None:
    low = head.lower()
    if re.search(r"aid to the church in need|kirche in not|acn-intl\.org|pontifical foundation", low):
        return "ACN"
    if re.search(r"patriarchatus latinus|latin patriarchate|lpj\b", low[:600]):
        return "LPJ"
    return None


def _addressee(head: str) -> str | None:
    m = re.search(r"\b(?:Dear|Cher|Chère|Caro|Lieber|Liebe)\s+([A-Z][^,\n:]{2,60})[,:\n]", head)
    return m[1].strip() if m else None


def _acn_contact(head: str) -> str | None:
    m = re.search(r"Contact:\s*(?:Section [^\n]*?\b(?:I{1,3}|IV|V)\s+)?([A-Z][a-zé]+(?: [A-Z][a-zé]+){1,2})", head)
    return m[1] if m else None


def _vendor(text: str) -> str | None:
    for line in text.splitlines()[:8]:
        line = line.strip(" |#*-")
        if 4 <= len(line) <= 70 and re.search(r"[A-Za-z؀-ۿ]{3}", line) and not re.search(
                r"invoice|receipt|proforma|quotation|date|فاتورة|page \d", line, re.I):
            return line
    return None


# ---------------------------------------------------------------- budgets

_COLS = [
    ("line", r"budget line|^item|description|activity|^details?$"),
    ("unit", r"^unit\b(?!.*(cost|price))"),
    ("quantity", r"quant|qty|^no\.? of|number of"),
    ("frequency", r"freq|times|days|months"),
    ("unit_cost", r"cost per unit|unit cost|unit price|price per"),
    ("total_eur", r"total.*(eur|euro)|in euro"),
    ("total_local", r"^total(?!.*(eur|euro|acn|request))|total.*local|total cost|total budget"),
    ("requested_acn", r"request|from acn|acn share|acn contribution"),
    ("lpj_contribution", r"lpj|own contribution|local contribution|contribution"),
    ("comment", r"comment|remark|note"),
]


def parse_budget_sheet(rows: list[list[str]]) -> tuple[list[dict], dict]:
    """Rows of a budget-shaped sheet in a fixed schema, plus sheet facts (currency, exchange rate)."""
    facts: dict = {}
    flat = " ".join(" ".join(r) for r in rows[:6] + rows[-8:])
    facts["currency"] = detect_currency(flat)
    for r in rows:
        joined = " ".join(r).lower()
        if "exchange rate" in joined:
            nums = [parse_amount(c) for c in r if parse_amount(c)]
            if nums:
                facts["exchange_rate"] = nums[-1]
    header_idx, mapping = None, {}
    for i, r in enumerate(rows[:15]):
        low = [c.lower().strip() for c in r]
        if any(re.search(r"budget line|item|description", c) for c in low) and any("total" in c for c in low):
            header_idx = i
            for j, c in enumerate(low):
                for name, pattern in _COLS:
                    if name not in mapping and c and re.search(pattern, c):
                        mapping[name] = j
                        break
            break
    if header_idx is None or "line" not in mapping:
        return [], facts
    out = []
    for r in rows[header_idx + 1:]:
        def get(name):
            j = mapping.get(name)
            return r[j] if j is not None and j < len(r) else ""
        line = get("line").strip()
        nums = {k: parse_amount(get(k)) for k in ("quantity", "frequency", "unit_cost", "total_local",
                                                    "total_eur", "requested_acn", "lpj_contribution")}
        if not line and not any(v for v in nums.values()):
            continue
        is_total = bool(re.match(r"^(grand )?total|^المجموع", line.lower()))
        out.append({"line": line or "(unnamed)", "unit": get("unit"), "comment": get("comment"),
                    "is_total": is_total, **nums})
    return out, facts


# ---------------------------------------------------------------- run

def _project_stage(types: set[str]) -> str:
    if types & {"narrative_report", "financial_report", "thank_you_letter"}:
        return "reported"
    if types & {"ack_of_receipt", "receipt", "invoice", "expense_document", "bank_document"}:
        return "implementation"
    if types & {"acn_approval_letter", "project_agreement"}:
        return "approved"
    return "proposal"


def run_build(cfg: dict) -> None:
    paths = paths_for(cfg)
    inv = pd.read_parquet(paths.inventory)
    ccfg, pcfg = cfg["classify"], cfg["projects"]
    rules = [(t, r) for t, r in ccfg["doc_types"]]
    dup_paths = inv[inv["sha256"].notna()].groupby("sha256")["path"].apply(list).to_dict()

    docs, budget_rows = [], []
    for row in inv[inv["is_canonical"] & inv["kind"].isin(["document", "image"])].itertuples():
        f = paths.extracted / f"{row.sha256}.json"
        ex = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"pages": [], "error": None}
        text = "\n\n".join(p["text"] for p in ex["pages"])
        folder = row.path.rsplit("/", 1)[0] if "/" in row.path else ""
        proj_folder, proj_name, above = project_of(row.path, cfg)
        acn_p, ga_p = refs_in_path(row.name.rsplit(".", 1)[0])
        acn_t, ga_t = refs_in_text(text[:6000])
        methods = Counter(p["method"] for p in ex["pages"])
        confs = [p["ocr_conf"] for p in ex["pages"] if p.get("ocr_conf") is not None]
        doc_type = "photos" if row.kind == "image" and not text.strip() else classify_doc_type(
            row.name, folder, text, rules)
        d = find_date(text[:2500], ccfg["date_min_year"], ccfg["date_max_year"])
        head = text[:2500]
        doc = {
            "doc_id": row.sha256[:16], "sha256": row.sha256, "source_path": row.path, "file_name": row.name,
            "duplicate_paths": [p for p in dup_paths.get(row.sha256, []) if p != row.path],
            "ext": row.ext, "kind": row.kind, "bytes": int(row.bytes), "file_mtime": row.mtime,
            "project_folder": proj_folder, "project_folder_name": proj_name, "group_path": "/".join(above),
            "doc_type": doc_type, "doc_date": d.isoformat() if d else None,
            "language": detect_language(text) if text.strip() else "none",
            "version": _version(row.path, ccfg["version_markers"]),
            "is_signed": bool(re.search(ccfg["signed_marker"], row.path, re.I)),
            "acn_refs": list(dict.fromkeys(acn_p + acn_t)), "ga_refs": list(dict.fromkeys(ga_p + ga_t)),
            "sender_org": _sender(head), "addressee": _addressee(head), "acn_contact": _acn_contact(head),
            "currency": detect_currency(text[:8000]) if text else None,
            "amount_total": total_amount(text) if doc_type in {"invoice", "receipt", "proforma_invoice", "quotation",
                                                               "expense_document"} else None,
            "amount_grant_eur": grant_amount(text) if doc_type in {"acn_approval_letter", "project_agreement",
                                                                   "ack_of_receipt", "correspondence"} else None,
            "vendor": _vendor(text) if doc_type in {"invoice", "receipt", "proforma_invoice", "quotation"} else None,
            "pages": len(ex["pages"]), "chars": len(text),
            "extraction_method": "+".join(sorted(methods)) if methods else "none",
            "ocr_pages": methods.get("ocr", 0),
            "ocr_conf": round(sum(confs) / len(confs), 1) if confs else None,
            "has_table": bool(ex.get("sheets")) or "\n|" in text,
            "error": ex.get("error"),
        }
        docs.append(doc)
        for sheet in ex.get("sheets") or []:
            lines, facts = parse_budget_sheet(sheet["rows"])
            for i, b in enumerate(lines):
                budget_rows.append({"doc_id": doc["doc_id"], "source_path": row.path, "sheet": sheet["sheet"],
                                    "row_no": i, "currency": facts.get("currency"),
                                    "exchange_rate": facts.get("exchange_rate"), **b})

    ddf = pd.DataFrame(docs)

    # ---- projects: one per project folder, merged when two folders carry the same reference
    projects: dict[str, dict] = {}
    folder_key: dict[str, str] = {}
    for folder, g in ddf.groupby("project_folder"):
        name = g["project_folder_name"].iloc[0]
        acn_f, ga_f = refs_in_path(name)
        key = f"acn:{acn_f[0]}" if acn_f else f"ga:{ga_f[0]}" if ga_f else f"dir:{_slug(folder)}"
        folder_key[folder] = key
        p = projects.setdefault(key, {"project_key": key, "folders": [], "names": [], "acn": Counter(),
                                      "ga": Counter(), "groups": set()})
        p["folders"].append(folder)
        p["names"].append(name)
        p["groups"].update(x for x in g["group_path"].iloc[0].split("/") if x)
        for r in acn_f:
            p["acn"][r] += 100           # the folder name is the strongest evidence
        for r in ga_f:
            p["ga"][r] += 100
        for refs in g["acn_refs"]:
            p["acn"].update(refs)
        for refs in g["ga_refs"]:
            p["ga"].update(refs)
    ddf["project_key"] = ddf["project_folder"].map(folder_key)

    # donors read from folder names (no donors.by_collection line) are looked for in documents too
    dcfg, folder_donors = with_folder_donors(pcfg.get("donors") or {}, [f for p in projects.values()
                                                                        for f in p["folders"]])
    prows = []
    for key, p in projects.items():
        g = ddf[ddf["project_key"] == key]
        is_general = all(n.endswith("(general)") or n == "(root files)" for n in p["names"])
        title = p["names"][0] if is_general else max((_clean_title(n) for n in p["names"]), key=len)
        evidence = " ".join(p["folders"]) + " " + " ".join(g["file_name"]) + " " + " ".join(p["groups"])
        country_path = [c for c in pcfg["countries"] if any(c.lower() == s.lower() for f in p["folders"]
                                                             for s in f.split("/"))]
        texts = _project_text_sample(paths, g)
        country_hits = _keyword_hits(" ".join(p["folders"]) * 5 + " " + texts, pcfg["countries"])
        country = country_path[0] if country_path else (country_hits.most_common(1)[0][0] if country_hits else None)
        entities = [e for e, _ in _keyword_hits(evidence + " " + texts, pcfg["entities"]).most_common(3)]
        donor = donor_of(p["folders"], dcfg)
        mentioned = funders_mentioned(_project_full_text(paths, g), dcfg, exclude=donor)
        category = None
        for source in (title, evidence, texts):
            hits = _keyword_hits(source, pcfg["categories"])
            if hits:
                category = max(hits, key=lambda c: (hits[c], -list(pcfg["categories"]).index(c)))
                break
        acn = [r for r, _ in p["acn"].most_common()]
        ga = [r for r, _ in p["ga"].most_common()]
        years = [int(f) for f in re.findall(r"(?:^|/)((?:19|20)\d{2})(?:/|$)", "/".join(p["folders"]))]
        year = 2000 + int(acn[0][:2]) if acn and p["acn"][acn[0]] >= 100 else (
            years[0] if years else 2000 + int(ga[0][-2:]) if ga else None)
        types = set(g["doc_type"])
        budget_ids = set(g.loc[g["version"] != "old", "doc_id"])
        latest_budget = [b for b in budget_rows if b["doc_id"] in budget_ids]
        totals = [b for b in latest_budget if b["is_total"]]
        req = max((b["requested_acn"] or 0 for b in totals), default=0) or None
        tot_eur = max((b["total_eur"] or 0 for b in totals), default=0) or None
        tot_local = max((b["total_local"] or 0 for b in totals), default=0) or None
        approved = g.loc[g["doc_type"] == "acn_approval_letter", "amount_grant_eur"].dropna()
        acked = g.loc[g["doc_type"] == "ack_of_receipt", "amount_grant_eur"].dropna()
        dates = sorted(x for x in g["doc_date"].dropna())
        prows.append({
            "project_key": key, "title": title, "is_general_folder": is_general,
            "folders": p["folders"], "acn_ref": acn[0] if acn and p["acn"][acn[0]] >= 2 else None,
            "acn_refs_all": acn[:8], "ga_ref": ga[0] if ga else None, "ga_refs_all": ga[:8],
            "package_item": next((_package_item(n) for n in p["names"] if _package_item(n)), None),
            "country": country, "entities": entities, "donor": donor, "funders_mentioned": mentioned,
            "category": category, "funding_year": year,
            "stage": _project_stage(types),
            "budget_total_local": tot_local, "budget_currency": next(
                (b["currency"] for b in totals if b["currency"]), None),
            "budget_total_eur": tot_eur, "amount_requested_acn": req,
            "amount_approved_eur": float(approved.iloc[0]) if len(approved) else (
                float(acked.iloc[0]) if len(acked) else None),
            "first_doc_date": dates[0] if dates else None, "last_doc_date": dates[-1] if dates else None,
            "n_documents": int(len(g)), "doc_types": dict(Counter(g["doc_type"])),
            "n_photos": int(((inv["kind"] == "image") & inv["path"].apply(
                lambda s: any(s.startswith(f + "/") for f in p["folders"]))).sum()),
            "ref_tokens": ref_tokens(acn[:3], ga[:3]),
        })
    pdf = pd.DataFrame(prows).sort_values(["funding_year", "title"], na_position="last")

    meta = pdf.set_index("project_key")
    ddf["is_latest"] = ddf["version"] != "old"
    ddf["project_title"] = ddf["project_key"].map(meta["title"])
    ddf["country"] = ddf["project_key"].map(meta["country"])
    ddf["category"] = ddf["project_key"].map(meta["category"])
    ddf["funding_year"] = ddf["project_key"].map(meta["funding_year"])
    ddf["project_acn_ref"] = ddf["project_key"].map(meta["acn_ref"])
    ddf["project_ga_ref"] = ddf["project_key"].map(meta["ga_ref"])

    bdf = pd.DataFrame(budget_rows)
    if len(bdf):
        bdf["project_key"] = bdf["doc_id"].map(ddf.set_index("doc_id")["project_key"])

    ddf.to_parquet(paths.documents, index=False)
    pdf.to_parquet(paths.work / "projects.parquet", index=False)
    bdf.to_parquet(paths.work / "budget_lines.parquet", index=False)
    _report(paths, ddf, pdf, bdf, folder_donors)
    log(f"build: {len(ddf)} documents, {len(pdf)} projects, {len(bdf)} budget rows")


def _project_text_sample(paths, g: pd.DataFrame, per_doc: int = 1500, total: int = 30000) -> str:
    out, n = [], 0
    priority = {"project_description": 0, "application_form": 1, "acn_approval_letter": 2, "endorsement_letter": 3}
    for r in sorted(g.itertuples(), key=lambda r: priority.get(r.doc_type, 9)):
        f = paths.extracted / f"{r.sha256}.json"
        if not f.exists():
            continue
        t = " ".join(p["text"] for p in json.loads(f.read_text(encoding="utf-8"))["pages"])[:per_doc]
        out.append(t)
        n += len(t)
        if n > total:
            break
    return " ".join(out)


def _report(paths, ddf: pd.DataFrame, pdf: pd.DataFrame, bdf: pd.DataFrame, folder_donors: list[str]) -> None:
    lines = ["# Build report", "", f"- documents: {len(ddf)}", f"- projects: {len(pdf)}",
             f"- budget rows: {len(bdf)}", "", "## Documents by type", ""]
    lines += [f"- {k}: {v}" for k, v in ddf["doc_type"].value_counts().items()]
    lines += ["", "## Extraction", ""]
    lines += [f"- {k}: {v}" for k, v in ddf["extraction_method"].value_counts().items()]
    low = ddf[(ddf["ocr_conf"].notna()) & (ddf["ocr_conf"] < 60)]
    lines += ["", f"## Low OCR confidence (< 60): {len(low)} documents", ""]
    lines += [f"- {r.ocr_conf} {r.source_path}" for r in low.sort_values("ocr_conf").head(40).itertuples()]
    lines += ["", "## Languages", ""] + [f"- {k}: {v}" for k, v in ddf["language"].value_counts().items()]
    lines += ["", "## Donors", ""]
    lines += [f"- {k}: {v} projects" for k, v in pdf["donor"].fillna("unknown").value_counts().items()]
    if folder_donors:
        lines += ["", "Read from folder names (no line in config.yaml donors.by_collection; add one to give a "
                  "fuller name): " + ", ".join(folder_donors)]
    lines += ["", "## Projects", "", "| key | title | donor | year | country | category | stage | docs | requested | approved |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    def cell(v, fmt="{}"):
        return "" if v is None or pd.isna(v) else fmt.format(v)

    for r in pdf.itertuples():
        lines.append(f"| {r.project_key} | {r.title[:60]} | {cell(r.donor)} | {cell(r.funding_year, '{:.0f}')} | {cell(r.country)} | "
                     f"{cell(r.category)} | {r.stage} | {r.n_documents} | {cell(r.amount_requested_acn, '{:,.0f}')} | "
                     f"{cell(r.amount_approved_eur, '{:,.0f}')} |")
    errs = ddf[ddf["error"].notna()]
    lines += ["", f"## Extraction errors: {len(errs)}", ""] + [f"- {r.source_path}: {r.error}" for r in errs.itertuples()]
    (paths.reports / "build_report.md").write_text("\n".join(lines), encoding="utf-8")

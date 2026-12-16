# lpj_rag — offline RAG over the ACN pastoral projects archive

Everything runs on this machine. The source is `RAG_LPJ` itself: every folder in it (`14. ACN pastoral
projects`, `13. Friends of the Holy Land (FHL)`, any you add) is scanned and only read, except the
pipeline's own folders -- `pipeline/` and `work/` are always skipped, whatever `config.yaml` says.
Each top-level folder is a collection of projects (`projects.top_level_is_collection`). All outputs go
to `../work`. Models load from the local Hugging Face cache (`HF_HUB_OFFLINE=1` is
forced), and the answer step only talks to Ollama on `127.0.0.1`.

## Run

```bash
cd RAG_LPJ/pipeline                                 # in the AI-IZ repo
.venv/Scripts/python -m lpj_rag all                 # inventory -> extract -> build -> chunk -> index
.venv/Scripts/python -m lpj_rag search "approval letter 23/00061"
.venv/Scripts/python -m lpj_rag ask "How much did ACN grant for vehicles in Jordan?"
.venv/Scripts/python -m lpj_rag sql "select title, acn_ref, amount_approved_eur from projects"
```

### Chat in Codex Sentinel (LPJ RAG tab)

```bash
.venv/Scripts/python -m lpj_rag serve               # leave running; listens on 127.0.0.1:8765
```

Then open the **LPJ RAG** tab in Codex Sentinel (the AI-IZ repo this folder lives in). The service
exposes `GET /health` (counts only), `POST /ask` (`{"question": ..., "model": ...}`, streamed
as newline-delimited JSON events) and `POST /build` / `GET /build`: the tab's **Build / update index**
button runs `all` in a child process and shows each step's progress; questions are refused until it
ends, and its log goes to `work/reports/last_build.log`. Only one build runs at a time
(`work/build.lock`, also for `all` run by hand). It refuses to bind to anything but loopback unless
`serve.allow_remote: true`. Ollama must be running; the tab's size selector picks the model.

Stages can run one at a time (`inventory`, `extract`, `build`, `chunk`, `index`). Extraction is
cached per file hash in `work/extracted/`, and embeddings per text hash in `work/embeddings.parquet`,
so after adding documents re-running `all` (or the tab's build button) only processes what is new.

## What each stage does

| stage | output | notes |
|---|---|---|
| inventory | `inventory.parquet` | hashes every file, unpacks zip/rar into `work/unpacked/`, marks exact duplicates (prefers non-OLD copies), skips Thumbs.db and `~$` lock files |
| extract | `extracted/<sha256>.json` | PDF text layer; pages with < 50 chars are OCRed with Tesseract `eng+ara` (+`heb` for Israel/VMAS paths) at 300 dpi with word confidences; .docx with headings and tables; .doc via LibreOffice; .xlsx as cell grids |
| build | `projects.parquet`, `documents.parquet`, `budget_lines.parquet`, `reports/build_report.md` | project = first folder below year/country/grouping folders; folders sharing an ACN ref are merged; doc type, date, language, version, refs, sender, amounts; budget sheets parsed into a fixed schema |
| chunk | `chunks.parquet` | project card per project; short docs whole; long docs split at headings/form questions (target 450, max 550 tokens, 60 overlap); sheets as summary + token-bounded table chunks with the header repeated; every chunk gets a `[Project …] [Document …] [Section …]` header |
| index | `lpj.sqlite`, `lancedb/` | SQLite tables + FTS5 (BM25, Arabic letter folding) and LanceDB vectors (bge-m3, 1024-d) with the metadata columns |

## Retrieval

`search` fuses BM25 and vector results (reciprocal rank fusion), restricts to a project when the
query names its reference (`23/00116`, `GA 369 22`, `2400125` …), boosts matching country / year /
document type and the latest versions, then reranks with `bge-reranker-v2-m3`.

`ask` builds the context per project (project card first, then chunks tagged `[S1]…` with file and
page) and, for questions about amounts or counts, adds a `[FACTS]` table straight from the registry.

## Metadata (chunks table)

`project_key, project_title, acn_ref, ga_ref, country, entities, category, funding_year, stage,
doc_id, doc_type, doc_date, language, version, is_latest, source_path, file_name, section_title,
page_start, page_end, extraction_method, ocr_conf, currency, amount_total, vendor, ref_tokens`

## Tuning

All keyword lists (grouping folders, countries, entities, categories, doc-type rules) are in
`config.yaml`. To fix a project assignment by hand, add a path prefix under `projects.aliases`.
Check `work/reports/build_report.md` after each build: it lists the projects, low-confidence OCR
pages and extraction errors.

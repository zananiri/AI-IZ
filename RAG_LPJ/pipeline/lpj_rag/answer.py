"""Context assembly and the local LLM call (Ollama on 127.0.0.1 only).

The context is grouped by project: each project's card first, then its retrieved chunks, each
tagged [S1], [S2] ... with file and page so the model can cite them. Questions about amounts,
totals or counts also get a table of the registry figures (the "facts" block), so numbers come
from parsed budgets and letters rather than from the model's arithmetic over fragments.

Questions that ask for a whole list ("list all projects", "which donors ...") cannot be answered
from the top excerpts, which hold only a few projects: they get the complete registry instead, and
questions about donors get every donor with its projects (the "donors" block).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .refs import query_ref_tokens
from .search import Searcher

NUMERIC = re.compile(r"how much|how many|total|sum|amount|budget|cost|spent|grant|funded|funding|eur\b|€|jod|nis|"
                     r"\bils\b|price|paid|requested|approved|كم|مجموع|مبلغ", re.I)
DONOR = re.compile(r"donor|funder|sponsor|benefactor|financ(ed|ier|iers|ing)\b|funded by|who (funded|paid|supported|supports)|"
                   r"مانح|ممول|متبرع|داعم", re.I)
# A request for a whole list of projects, donors or grants (not "all the invoices of project X").
LISTING = re.compile(r"\blist\b|\ball\b|\bevery\b|\beach\b|how many|which|enumerate|\bكل\b|جميع|قائمة|\bأي\b", re.I)
LISTED = re.compile(r"project|grant|donor|funder|sponsor|مشروع|مشاريع|منح|مانح|ممول", re.I)
LIST_COLUMNS = ["title", "donor", "funders_mentioned", "funding_year", "country", "category", "stage"]
FACTS_SHARE = 0.6           # at most this share of search.max_context_chars goes to the registry table

SYSTEM = """You are the research assistant of the Projects' Development Office of the Latin Patriarchate of
Jerusalem (LPJ). You answer questions about the office's projects, funded by several donors (Aid to the Church in Need
(ACN), Friends of the Holy Land (FHL) and others).

Rules:
- Use ONLY the sources below. If they do not contain the answer, say so and name what is missing.
- Cite every factual sentence with its source tag, e.g. [S3]. Project cards are tagged [P1], [P2]; the
  registry table is [FACTS].
- Give amounts with their currency exactly as written in the sources; do not convert currencies unless a
  source gives the exchange rate. Say when figures come from different documents or versions.
- Some sources are OCR of scanned or Arabic documents and may contain recognition errors: treat odd
  numbers or names with caution and say so.
- Prefer the latest version of a document over ones marked "version: old".
- The excerpts [S..] are only the few passages that matched best: never treat them as a complete list.
  For "list all" / "which" / "how many" questions, use the [DONORS] and [FACTS] blocks, which cover every
  project in the registry, and say so if one was cut for space. Name every donor in [DONORS]; funders
  only "named in project documents" are not confirmed donors: list them separately, as named.
- If the question asks for a PowerPoint, slides or a presentation, write its content: a short section per
  slide (a heading, then bullets with the facts and their source tags). The app turns your answer into the
  PowerPoint file, so never say that you cannot create files or presentations.
- Answer in the language of the question. Be concise: a direct answer first, then the supporting details."""


def build_context(s: Searcher, question: str, max_chars: int) -> tuple[str, list[dict]]:
    res = s.search(question)
    keys = list(dict.fromkeys(h["project_key"] for h in res.hits))
    cards = s.project_cards(keys)
    parts, sources, used = [], [], 0

    listing = bool(LISTING.search(question) and LISTED.search(question))
    numeric = bool(NUMERIC.search(question))
    if DONOR.search(question):
        donors = s.donor_summary(res.filters)
        parts.append(donors)
        used += len(donors)
    if listing or numeric:
        pk, f = res.filters.get("project_keys"), res.filters
        # A list question covers the whole registry (or the countries/years it names); a numeric one
        # the projects retrieval found, unless it names countries or years.
        scope = pk or (None if listing or f.get("countries") or f.get("years") else keys)
        df = s.projects_frame(f, scope)
        if listing and not numeric:
            # compact, so all ~80 projects fit: "ACN" for "ACN (Aid to the Church in Need)", long titles cut
            df = df[LIST_COLUMNS].assign(title=df["title"].str.slice(0, 70),
                                         donor=df["donor"].fillna("unknown").str.split(" ").str[0])
        df["funding_year"] = df["funding_year"].astype("Int64")
        if len(df):
            facts = registry_block(df, int(max_chars * FACTS_SHARE) - used)
            parts.append(facts)
            used += len(facts)

    n = 0
    for pi, key in enumerate(keys, 1):
        if key in cards:
            card = f"[P{pi}] {cards[key]}"
            if used + len(card) < max_chars * 0.4 or pi == 1:
                parts.append(card)
                used += len(card)
        for h in [h for h in res.hits if h["project_key"] == key]:
            if h["chunk_type"] == "project_card":
                continue
            n += 1
            block = f"[S{n}] {h['context_header']}\n{h['text']}"
            if used + len(block) > max_chars:
                block = block[: max(0, max_chars - used)]
            if not block:
                break
            parts.append(block)
            used += len(block)
            sources.append({"tag": f"S{n}", "path": h["source_path"], "page": h["page_start"],
                            "doc_type": h["doc_type"], "score": round(h["score"], 3)})
    return "\n\n---\n\n".join(parts), sources


def registry_block(df, budget: int) -> str:
    """The registry table as CSV, as many whole rows as fit in `budget` characters; a cut is said."""
    head = "[FACTS] Project registry (parsed from budgets and donor letters; blank = not found)"
    for n in range(len(df), 0, -1):
        csv = df.head(n).to_csv(index=False)
        note = (f", all {len(df)} projects:" if n == len(df) else
                f", first {n} of {len(df)} projects (the rest were cut for space; a narrower question, "
                f"e.g. by country or year, gets them):")
        if len(head) + len(note) + len(csv) + 1 <= budget or n == 1:
            return head + note + "\n" + csv
    return head + ": (no projects)"


def _check_local(url: str) -> None:
    if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"llm.host must be local (got {url}): this pipeline never sends data off the machine")


def _ollama(cfg: dict, path: str, payload: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(cfg["llm"]["host"].rstrip("/") + path,
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def unload_other_models(cfg: dict, keep: str) -> list[str]:
    """Ask Ollama to drop every loaded model except `keep`, to free RAM before loading it."""
    try:
        loaded = [m["name"] for m in _ollama(cfg, "/api/ps").get("models", [])]
    except (OSError, ValueError):
        return []
    dropped = []
    for name in loaded:
        if name != keep:
            try:
                _ollama(cfg, "/api/generate", {"model": name, "keep_alive": 0}, timeout=60)
                dropped.append(name)
            except (OSError, ValueError):
                pass
    return dropped


def _ollama_error(e: urllib.error.HTTPError, model: str) -> RuntimeError:
    """Ollama's own message instead of a bare 'HTTP Error 500', with a hint for out-of-memory."""
    try:
        detail = json.loads(e.read() or b"{}").get("error", "")
    except (OSError, ValueError):
        detail = ""
    if re.search(r"out[- ]of[- ]memory|failed to allocate|alloc_buffer", detail, re.I):
        return RuntimeError(f"Not enough free memory to load {model}. Close other programs (or other Ollama "
                            f"models), or pick the smaller model size, and ask again.")
    return RuntimeError(f"Ollama error {e.code} for {model}: {detail[:300] or e.reason}")


def ollama_stream(cfg: dict, system: str, user: str, model: str | None = None, history: list[dict] | None = None):
    """Yields the answer's text pieces as Ollama streams them. `think` is sent as false: Gemma 4
    reasons by default otherwise, which is slow and spends the context on hidden tokens.
    `history` are earlier chat messages ({"role", "content"}) placed between the system prompt and
    `user`."""
    lcfg = cfg["llm"]
    _check_local(lcfg["host"])
    model = model or lcfg["model"]
    if lcfg.get("unload_other_models"):
        unload_other_models(cfg, model)
    body = json.dumps({"model": model, "stream": True, "think": False, "keep_alive": lcfg.get("keep_alive", "5m"),
                       "options": {"temperature": lcfg["temperature"], "num_ctx": lcfg["num_ctx"]},
                       "messages": [{"role": "system", "content": system}, *(history or []),
                                    {"role": "user", "content": user}]})
    req = urllib.request.Request(lcfg["host"].rstrip("/") + "/api/chat", data=body.encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        raise _ollama_error(e, model) from None
    with resp as r:
        for line in r:
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("error"):
                raise RuntimeError(f"Ollama: {msg['error']}")
            piece = (msg.get("message") or {}).get("content") or ""
            if piece:
                yield piece
            if msg.get("done"):
                break


def ollama_chat(cfg: dict, system: str, user: str, model: str | None = None) -> str:
    text = "".join(ollama_stream(cfg, system, user, model))
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def format_sources(sources: list[dict]) -> str:
    return "\n".join(f"[{x['tag']}] {x['path']} (p.{x['page']}, {x['doc_type']})" for x in sources)


# Follow-ups: the last few turns go to the model, each answer cut to this many characters (the
# sources take most of the context window: search.max_context_chars, llm.num_ctx).
HISTORY_TURNS = 3
HISTORY_ANSWER_CHARS = 1200


def search_query(question: str, history: list[dict] | None) -> str:
    """What to search for. A follow-up that names no project, ACN or GA number of its own ("and
    its final report?") is searched together with the previous question, which named it."""
    if not history or query_ref_tokens(question):
        return question
    return f"{history[-1]['question']}\n{question}"


def history_messages(history: list[dict] | None) -> list[dict]:
    """The earlier turns as chat messages for the model, answers shortened."""
    messages = []
    for turn in (history or [])[-HISTORY_TURNS:]:
        answer = turn["answer"]
        if len(answer) > HISTORY_ANSWER_CHARS:
            answer = answer[:HISTORY_ANSWER_CHARS] + " ..."
        messages += [{"role": "user", "content": turn["question"]}, {"role": "assistant", "content": answer}]
    return messages


def answer_events(cfg: dict, question: str, searcher: Searcher | None = None, model: str | None = None,
                  history: list[dict] | None = None):
    """The answer as events, for the chat UI: {"event": "status"|"sources"|"delta"|"done"|"error", ...}.
    `history` are the chat's earlier turns ({"question", "answer"}, oldest first): the follow-up is
    searched with the previous question when it names no project itself, and the model sees them."""
    s = searcher or Searcher(cfg)
    yield {"event": "status", "message": "Searching the project files"}
    context, sources = build_context(s, search_query(question, history), cfg["search"]["max_context_chars"])
    if not context:
        yield {"event": "delta", "text": "No matching documents were found."}
        yield {"event": "done"}
        return
    yield {"event": "sources", "sources": sources}
    yield {"event": "status", "message": "Writing the answer"}
    for piece in ollama_stream(cfg, SYSTEM, f"Sources:\n\n{context}\n\n===\nQuestion: {question}", model,
                               history_messages(history)):
        yield {"event": "delta", "text": piece}
    yield {"event": "done"}


def answer(cfg: dict, question: str) -> dict:
    s = Searcher(cfg)
    context, sources = build_context(s, question, cfg["search"]["max_context_chars"])
    if not context:
        return {"answer": "No matching documents were found.", "context": "", "sources": []}
    text = ollama_chat(cfg, SYSTEM, f"Sources:\n\n{context}\n\n===\nQuestion: {question}")
    refs = format_sources(sources)
    return {"answer": text + ("\n\nSources:\n" + refs if refs else ""), "context": context, "sources": sources}

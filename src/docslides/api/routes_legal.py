"""Legal tab endpoints.

  * POST /api/legal-chat + GET /api/legal-events/{job_id}: runs one turn of
    the grounded Israeli-law pipeline (legal/pipeline.py) and streams it:
    "status" per stage, Pass 0's chain-of-thought as a single "reasoning_delta"
    (the pipeline runs each pass as one call rather than token-streamed, so
    this arrives as one chunk rather than incrementally -- the general chat
    tab's reasoning panel displays it the same way either way), the answer as
    "content_delta" (citation tokens rendered as [n] footnote markers), a
    "citations" event with the footnotes (law, section, effective range,
    relation, verified or not), and a "legal_report" event with the spec
    section 9 output (research memorandum, escalation, coverage gaps).
    `messages` carries the earlier Question-mode turns of the chat, the new
    question last: a follow-up ("and the deadline to appeal?") is first
    rewritten into a question that stands on its own, then answered by the
    same grounded pipeline. A document attached earlier in the chat comes
    again as `attachment_path`.
  * POST /api/legal-case: the same, for a case instead of a question
    (legal/pipeline.run_case_turn) -- the answer is a paralegal work file
    ending in a recommended next step, streamed over the same events, so
    GET /api/legal-events/{job_id} serves both. A case can come with a whole
    case folder (`documents`, each uploaded through /api/upload first): every
    document is read, and analyzed one by one when they don't fit the case
    file together, before the work file is written from them.
  * POST /api/legal-case-files: the "Case files chat" mode -- a question answered from the
    attorney's own indexed case files in legal_data/ (legal/case_files.py), optionally within one
    `matter`, with the earlier turns of `messages` as the conversation. Same events again.
  * POST /api/case-files/index: (re-)indexes legal_data/ -- new and changed files only -- and
    returns what was done; GET /api/case-files/matters lists the indexed matters.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from docslides.api.events import SESSION_HEADER, Event, event_bus
from docslides.legal import case_files
from docslides.legal.pipeline import LegalTurnResult, run_case_turn, run_legal_turn
from docslides.llm.client import (
    ChatMessage,
    LLMCallSite,
    SamplingParams,
    get_legal_orchestrator_client,
    model_size,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api", tags=["legal"])


class CaseDocument(BaseModel):
    path: str  # server-side path from a prior /api/upload call
    name: str  # the file's original name, as the case folder had it


class LegalChatRequest(BaseModel):
    messages: list[dict]  # [{"role": "user"|"assistant"|"system", "content": str}]
    attachment_path: str | None = None  # server-side path from a prior /api/upload call
    documents: list[CaseDocument] | None = None  # a case folder's files (/api/legal-case only)
    model_size: str | None = None  # the UI's model-size choice (config.model_sizes); None = the configured models
    matter: str | None = None  # case-files chat only: one matter (legal_data/ subfolder); None = all


TurnFn = Callable[..., Awaitable[LegalTurnResult]]

# A follow-up is read with the last few question/answer pairs of the chat, each answer cut short.
_FOLLOWUP_TURNS = 3
_FOLLOWUP_ANSWER_CHARS = 1500

_FOLLOWUP_PROMPT = (
    "You rewrite the user's latest message in a legal research chat so that it can be researched on "
    "its own. Use the earlier turns only to resolve what the latest message refers to (pronouns, "
    "\"that law\", \"the deadline\", \"and in the case of...\"): name the law, article, situation "
    "or document it is about. If it already stands on its own, or starts a new topic, return it "
    "unchanged. Keep its language and its wording otherwise; do not answer it. Return only the "
    "rewritten question."
)


def _question_pairs(messages: list[dict]) -> list[tuple[str, str]]:
    """The user/assistant pairs of `messages` (the earlier turns, the UI sends them in pairs)."""
    return [
        (str(q.get("content") or "").strip(), str(a.get("content") or "").strip())
        for q, a in zip(messages[::2], messages[1::2])
        if q.get("role") == "user" and a.get("role") == "assistant" and q.get("content") and a.get("content")
    ]


async def _standalone_question(question: str, earlier: list[dict]) -> str:
    """`question` rewritten with the chat's earlier turns so it can be researched on its own --
    the pipeline plans, retrieves and verifies from the question alone. Unchanged with no earlier
    turns, or when the rewrite fails or runs away."""
    pairs = _question_pairs(earlier)[-_FOLLOWUP_TURNS:]
    if not pairs or not question.strip():
        return question
    transcript = "\n\n".join(
        f"User: {q}\nAssistant: {a[:_FOLLOWUP_ANSWER_CHARS]}{'...' if len(a) > _FOLLOWUP_ANSWER_CHARS else ''}"
        for q, a in pairs
    )
    try:
        rewritten = await get_legal_orchestrator_client().complete_text(
            [
                ChatMessage(role="system", content=_FOLLOWUP_PROMPT),
                ChatMessage(role="user", content=f"Earlier turns:\n{transcript}\n\nLatest message:\n{question}"),
            ],
            LLMCallSite("legal_followup"),
            sampling=SamplingParams(temperature=0.0, max_tokens=400),
            enable_thinking=False,
        )
    except Exception as exc:  # noqa: BLE001 -- the question is still answered, as asked
        logger.warning("legal_followup_failed", error=str(exc))
        return question
    rewritten = rewritten.strip().strip('"').strip()
    if not rewritten or len(rewritten) > 3 * len(question) + 600:
        return question
    return rewritten


async def _run_turn(job_id: str, req: LegalChatRequest, turn: TurnFn) -> None:
    try:
        text = req.messages[-1]["content"] if req.messages else ""

        async def status(message: str) -> None:
            await event_bus.publish_status(job_id, message)

        if turn is run_legal_turn and req.messages[:-1]:
            await status("Reading the question in the context of the conversation")
            asked, text = text, await _standalone_question(text, req.messages[:-1])
            if text != asked:
                await status(f"Researching: {text}")

        kwargs: dict = {"attachment_path": req.attachment_path}
        if req.documents:
            kwargs["documents"] = [(d.path, d.name) for d in req.documents]
        if turn is _case_files_turn:
            kwargs = {"matter": req.matter, "messages": req.messages[:-1]}
        result = await turn(text, job_id, status, **kwargs)

        if result.analysis_notes:
            await event_bus.publish(job_id, Event(kind="reasoning_delta", data={"text": result.analysis_notes}))
        await event_bus.publish(job_id, Event(kind="content_delta", data={"text": result.display_answer}))
        await event_bus.publish(job_id, Event(kind="citations", data={"citations": result.footnotes}))
        await event_bus.publish(
            job_id,
            Event(
                kind="legal_report",
                data={
                    **result.output,
                    "escalation_reasons": result.escalation_reasons,
                    "reply_language": result.reply_language,
                    "notes": result.notes,
                    "audit_path": result.audit_path,
                },
            ),
        )
        await event_bus.publish_done(job_id)
    except Exception as exc:  # noqa: BLE001
        await event_bus.publish_error(job_id, str(exc))


def _start(req: LegalChatRequest, turn: TurnFn, session: str | None) -> dict:
    job_id = uuid.uuid4().hex[:12]
    with model_size(req.model_size):  # the job's task inherits it
        event_bus.start(job_id, _run_turn(job_id, req, turn), session)
    return {"job_id": job_id}


@router.post("/legal-chat")
async def legal_chat(req: LegalChatRequest, session: str | None = Header(default=None, alias=SESSION_HEADER)) -> dict:
    return _start(req, run_legal_turn, session)


@router.post("/legal-case")
async def legal_case(req: LegalChatRequest, session: str | None = Header(default=None, alias=SESSION_HEADER)) -> dict:
    return _start(req, run_case_turn, session)


async def _case_files_turn(text: str, job_id: str, status, matter: str | None, messages: list[dict]):
    """The earlier user/assistant pairs of `messages` become the chat's history."""
    history = [case_files.Turn(q["content"], a["content"]) for q, a in zip(messages[::2], messages[1::2])
               if q.get("role") == "user" and a.get("role") == "assistant"]
    return await case_files.run_chat_turn(text, job_id, status, matter or None, history)


@router.post("/legal-case-files")
async def legal_case_files(req: LegalChatRequest,
                           session: str | None = Header(default=None, alias=SESSION_HEADER)) -> dict:
    return _start(req, _case_files_turn, session)


@router.post("/case-files/index")
async def index_case_files() -> dict:
    try:
        reports = await asyncio.to_thread(case_files.index_folder)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return case_files.index_summary(reports)


@router.get("/case-files/matters")
async def case_file_matters() -> dict:
    return {"matters": case_files.matters()}


@router.get("/legal-events/{job_id}")
async def legal_events(job_id: str) -> EventSourceResponse:
    return EventSourceResponse(event_bus.stream(job_id))

"""One conversation per chat: each message goes with the chat's earlier turns, and a document
attached earlier in the chat comes again with follow-ups about it (ui/gradio_app._chat_history,
_chat_attachment, _legal_question_history; api/routes_chat._conversation; api/routes_legal
._standalone_question)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from docslides.api import routes_chat as rc
from docslides.api import routes_legal as rl
from docslides.llm.client import ChatMessage
from docslides.llm.schemas import ChatIntent
from docslides.ui import gradio_app as ui


class FakeGemma:
    model = "gemma4:12b"

    def __init__(self, intent: ChatIntent, answer: str = "") -> None:
        self.intent = intent
        self.answer = answer
        self.classified: list[str] = []
        self.streamed: list[list[ChatMessage]] = []
        self.specs: list[dict] = []

    async def complete_json(self, messages, call_site, schema, **_):
        if schema is ChatIntent:
            self.classified.append(messages[0].content)
            return self.intent
        raise AssertionError(f"unexpected JSON call: {schema.__name__}")

    async def complete_text(self, messages, call_site, **_):
        return self.answer

    async def stream_chat(self, messages, call_site, **_):
        self.streamed.append(messages)
        yield SimpleNamespace(kind="content", text="streamed")


@pytest.fixture
def run(monkeypatch):
    events: list[tuple[str, str]] = []

    async def publish(job_id, event):
        events.append((event.kind, event.data.get("text", "")))

    async def publish_status(job_id, message):
        events.append(("status", message))

    async def publish_done(job_id, **_):
        events.append(("done", ""))

    async def publish_error(job_id, message):
        events.append(("error", message))

    for name, fn in [("publish", publish), ("publish_status", publish_status),
                     ("publish_done", publish_done), ("publish_error", publish_error)]:
        monkeypatch.setattr(rc.event_bus, name, fn)
    monkeypatch.setattr(rc, "detect_language", lambda text: "en")

    def _run(gemma, messages, **request):
        monkeypatch.setattr(rc, "get_client", lambda: gemma)
        asyncio.run(rc._run_chat_turn("job-1", rc.ChatRequest(messages=messages, **request)))
        return events

    return _run


# --- the backend ------------------------------------------------------------------------------

def test_the_conversation_alternates_starts_with_the_user_and_keeps_the_new_turn():
    turns = rc._conversation([
        {"role": "assistant", "content": "Hello!"},          # an answer with no question before it
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "First question"},
        {"role": "user", "content": "asked again"},          # a stopped turn left two user turns
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "And the second?"},
    ])
    assert [(t.role, t.content) for t in turns] == [
        ("user", "First question\n\nasked again"),
        ("assistant", "First answer"),
        ("user", "And the second?"),
    ]


def test_only_the_last_turns_within_their_budget_are_kept(monkeypatch):
    many = [{"role": r, "content": f"{r} {i}"} for i in range(20) for r in ("user", "assistant")]
    turns = rc._conversation([*many, {"role": "user", "content": "now"}])
    assert len(turns) == rc._HISTORY_MAX_MESSAGES + 1 and turns[0].role == "user"
    assert turns[-1].content == "now"

    monkeypatch.setattr(rc, "count_tokens", lambda text: 10_000)  # every earlier turn is over budget
    assert [t.content for t in rc._conversation([*many, {"role": "user", "content": "now"}])] == ["now"]


def test_a_follow_up_is_answered_with_the_earlier_turns(run):
    gemma = FakeGemma(ChatIntent(wants_slides=False))
    run(gemma, [
        {"role": "user", "content": "Name three rivers in Spain."},
        {"role": "assistant", "content": "The Ebro, the Tagus and the Douro."},
        {"role": "user", "content": "Which of them is the longest one?"},
    ])
    sent = gemma.streamed[0]
    assert sent[0].role == "system"
    assert [(m.role, m.content) for m in sent[1:]] == [
        ("user", "Name three rivers in Spain."),
        ("assistant", "The Ebro, the Tagus and the Douro."),
        ("user", "Which of them is the longest one?"),
    ]


def test_translate_that_translates_the_last_answer(run, monkeypatch):
    translated = []

    async def fake_translation(job_id, client, text, source_lang, target_lang, glossary_id=None):
        translated.append((text, target_lang))

    monkeypatch.setattr(rc, "_stream_translation", fake_translation)
    gemma = FakeGemma(ChatIntent(wants_slides=False, wants_translation=True, target_lang="fr",
                                 instruction="Translate that into French"))
    run(gemma, [
        {"role": "user", "content": "Write a short welcome note."},
        {"role": "assistant", "content": "Welcome to the team!"},
        {"role": "user", "content": "Translate that into French"},
    ])
    assert translated == [("Welcome to the team!", "fr")]


def test_pasted_text_to_translate_is_still_the_pasted_text():
    assert not rc._refers_to_last_answer("Translate this into German:\nGood morning.", "Good morning.")
    assert not rc._refers_to_last_answer("Translate 'good morning' into Hebrew",
                                         "Translate 'good morning' into Hebrew")
    assert rc._refers_to_last_answer("Translate it into Hebrew", "Translate it into Hebrew")
    assert rc._refers_to_last_answer("Translate into Arabic", "")


def test_a_file_asked_for_in_a_follow_up_is_built_from_the_conversation(run, monkeypatch):
    seen = {}

    async def fake_spec(client, fmt, request, lang, identity, document_text=None, conversation=None):
        seen.update(fmt=fmt, request=request, document_text=document_text, conversation=conversation)
        raise RuntimeError("stop here")

    monkeypatch.setattr(rc, "generate_spec", fake_spec)
    gemma = FakeGemma(ChatIntent(wants_slides=False, document_format="pdf"))
    events = run(gemma, [
        {"role": "user", "content": "Plan a three-day visit to Bethlehem."},
        {"role": "assistant", "content": "Day 1: the Church of the Nativity..."},
        {"role": "user", "content": "Make that into a PDF"},
    ])
    assert seen["fmt"] == "pdf" and seen["document_text"] is None
    assert "Day 1: the Church of the Nativity" in seen["conversation"]
    assert "Plan a three-day visit" in seen["conversation"]
    assert events[-1] == ("error", "stop here")


def test_a_document_attached_earlier_is_used_for_a_follow_up(run, monkeypatch):
    async def fake_extract(job_id, path):
        return "The contract runs for two years.", "en"

    monkeypatch.setattr(rc, "extract_document_text", fake_extract)
    gemma = FakeGemma(ChatIntent(wants_slides=False))
    run(gemma, [
        {"role": "user", "content": "📎 contract.pdf\n\nSummarize it"},
        {"role": "assistant", "content": "A two-year contract."},
        {"role": "user", "content": "How long does it run?"},
    ], attachment_path="/uploads/contract.pdf", attachment_from_earlier_turn=True)
    sent = gemma.streamed[0]
    assert "The contract runs for two years." in sent[0].content
    assert [m.content for m in sent[1:]] == ["📎 contract.pdf\n\nSummarize it", "A two-year contract.",
                                             "How long does it run?"]
    assert "Earlier in this chat the user attached a document" in gemma.classified[0]


def test_new_pasted_material_replaces_a_document_attached_earlier(run, monkeypatch):
    async def fail_extract(job_id, path):
        raise AssertionError("the earlier document should not be read")

    monkeypatch.setattr(rc, "extract_document_text", fail_extract)
    gemma = FakeGemma(ChatIntent(wants_slides=False))
    pasted = "Summarize this:\n" + "A long pasted report. " * 80
    events = run(gemma, [{"role": "user", "content": pasted}],
                 attachment_path="/uploads/contract.pdf", attachment_from_earlier_turn=True)
    assert events[-1] == ("done", "")
    assert gemma.streamed[0][-1].content.startswith("Summarize this:")


# --- the Legal tab: a follow-up question is made to stand on its own ---------------------------

class FakeOrchestrator:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[list[ChatMessage]] = []

    async def complete_text(self, messages, call_site, **_):
        assert call_site.name == "legal_followup"
        self.prompts.append(messages)
        return self.reply


def test_a_legal_follow_up_is_rewritten_with_the_earlier_turns(monkeypatch):
    llm = FakeOrchestrator('"What is the deadline to appeal a dismissal under the labour law?"')
    monkeypatch.setattr(rl, "get_legal_orchestrator_client", lambda: llm)
    earlier = [{"role": "user", "content": "Can my employer dismiss me without notice?"},
               {"role": "assistant", "content": "Only in the cases the labour law lists [1]."}]
    question = asyncio.run(rl._standalone_question("And the deadline to appeal?", earlier))
    assert question == "What is the deadline to appeal a dismissal under the labour law?"
    assert "Can my employer dismiss me" in llm.prompts[0][1].content


def test_a_legal_question_without_earlier_turns_is_not_rewritten(monkeypatch):
    monkeypatch.setattr(rl, "get_legal_orchestrator_client", lambda: pytest.fail("no call expected"))
    assert asyncio.run(rl._standalone_question("What is a lease?", [])) == "What is a lease?"


def test_a_failed_rewrite_keeps_the_question(monkeypatch):
    class Broken:
        async def complete_text(self, *args, **kwargs):
            raise RuntimeError("model down")

    monkeypatch.setattr(rl, "get_legal_orchestrator_client", lambda: Broken())
    earlier = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    assert asyncio.run(rl._standalone_question("And then?", earlier)) == "And then?"


def test_the_legal_turn_researches_the_rewritten_question(monkeypatch):
    asked = []

    async def fake_turn(text, job_id, status, attachment_path=None):
        asked.append((text, attachment_path))
        raise RuntimeError("stop here")

    async def fake_standalone(question, earlier):
        return f"{question} (about leases)"

    async def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(rl, "run_legal_turn", fake_turn)
    monkeypatch.setattr(rl, "_standalone_question", fake_standalone)
    for name in ("publish", "publish_status", "publish_done", "publish_error"):
        monkeypatch.setattr(rl.event_bus, name, noop)
    req = rl.LegalChatRequest(messages=[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
                                        {"role": "user", "content": "And then?"}],
                              attachment_path="/uploads/lease.pdf")
    asyncio.run(rl._run_turn("job-1", req, rl.run_legal_turn))
    assert asked == [("And then? (about leases)", "/uploads/lease.pdf")]


# --- the UI -----------------------------------------------------------------------------------

def test_the_chat_history_leaves_out_what_the_ui_adds():
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a story"},
        {"role": "assistant", "content": "Once upon a time...\n\n_⏹ Stopped._"},
        {"role": "user", "content": "Again"},
        {"role": "assistant", "content": "_Waiting for model response..._"},
        {"role": "user", "content": [{"type": "text", "text": "Parts"}]},
        {"role": "assistant", "content": "Answer\n\n⚠️ connection lost"},
    ]
    assert ui._chat_history(history) == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a story"},
        {"role": "assistant", "content": "Once upon a time..."},
        {"role": "user", "content": "Again"},
        {"role": "user", "content": "Parts"},
        {"role": "assistant", "content": "Answer"},
    ]


def test_an_attachment_stays_with_the_chat_until_it_is_cleared(monkeypatch):
    uploads = []
    monkeypatch.setattr(ui, "_upload_file", lambda path: uploads.append(path) or {"path": f"/srv/{path}", "name": path})
    request = SimpleNamespace(session_hash="page-1")
    monkeypatch.setattr(ui, "_ATTACHED", {})

    attachment, earlier = ui._chat_attachment(["report.pdf"], [], request, "general")
    assert attachment == {"path": "/srv/report.pdf", "name": "report.pdf"} and not earlier

    history = [{"role": "user", "content": "📎 report.pdf\n\nSummarize"}, {"role": "assistant", "content": "..."}]
    assert ui._chat_attachment([], history, request, "general") == (attachment, True)
    assert ui._chat_attachment([], history, request, "legal") == (None, False)  # another chat
    assert ui._chat_attachment([], history, SimpleNamespace(session_hash="page-2"), "general") == (None, False)

    assert ui._chat_attachment([], [], request, "general") == (None, False)  # the chat was cleared
    assert ui._chat_attachment([], history, request, "general") == (None, False)  # and stays forgotten
    assert uploads == ["report.pdf"]


def test_reloading_the_page_forgets_its_attachments(monkeypatch):
    monkeypatch.setattr(ui, "_ATTACHED", {("page-1", "general"): {"path": "p", "name": "n"},
                                          ("page-2", "general"): {"path": "q", "name": "m"}})
    monkeypatch.setattr(ui.httpx, "Client", lambda **_: (_ for _ in ()).throw(ui.httpx.HTTPError("down")))
    ui._reset_session(SimpleNamespace(session_hash="page-1"))
    assert list(ui._ATTACHED) == [("page-2", "general")]


def test_legal_follow_ups_carry_only_the_question_turns():
    history = [
        {"role": "user", "content": "📎 lease.pdf"},
        {"role": "assistant", "content": "⚠️ **Escalation -- attorney review needed:**\n- x\n\nThe lease is valid [1].\n\n"
                                         "**Coverage gaps:** none\n\n_note_\n\n" + ui._LEGAL_DISCLAIMER},
        {"role": "user", "content": f"🗂️ **{ui.LEGAL_MODE_CASE}**\n\nMy case"},
        {"role": "assistant", "content": "Work file"},
        {"role": "user", "content": f"{ui._FILES_MARKER}\n\nWho signed?"},
        {"role": "assistant", "content": "The tenant [1]."},
        {"role": "user", "content": "Can the landlord end it early?"},
        {"role": "assistant", "content": "Only with notice [2]."},
    ]
    assert ui._legal_question_history(history) == [
        {"role": "user", "content": "(Review lease.pdf against the applicable law.)"},
        {"role": "assistant", "content": "The lease is valid [1]."},
        {"role": "user", "content": "Can the landlord end it early?"},
        {"role": "assistant", "content": "Only with notice [2]."},
    ]

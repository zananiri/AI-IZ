"""Agentic RAG: a PowerPoint asked for in the chat is made, not answered with text only. The
service writes the answer; lpj_deck_from_chat, chained after the send, builds the deck from that
answer (or from the whole chat when the request names no topic) and offers it in the PowerPoint box
(ui/gradio_app.py)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from docslides.ui import gradio_app as ui


@pytest.mark.parametrize("text, kind", [
    ("Make a PowerPoint about the donors", "turn"),
    ("Can you create a presentation of project 23/00116?", "turn"),
    ("اعمل عرض تقديمي عن المانحين", "turn"),
    ("Make a PowerPoint of this", "chat"),
    ("Turn this chat into slides", "chat"),
    ("give me the deck of the above answers", "chat"),
    ("اعمل عرض تقديمي من هذه المحادثة", "chat"),
    ("List all donors", None),
    ("What does the presentation of project GA 369 22 say?", None),
    ("How many slides were in the ACN report?", None),
])
def test_deck_requests_are_recognised(text, kind):
    assert ui._deck_request(text) == kind


@pytest.fixture
def decks(monkeypatch, tmp_path):
    """Records the turns each deck is made from, instead of calling the model."""
    made = []

    async def fake_deck(turns, size):
        made.append(turns)
        return tmp_path / "agentic_rag.pptx"

    monkeypatch.setattr(ui, "_rag_chat_deck", fake_deck)
    return made


def test_a_request_with_a_topic_makes_the_deck_from_its_answer(decks):
    history = [
        {"role": "user", "content": "Who funded the bus?"},
        {"role": "assistant", "content": "ACN [[S1]](/api/lpj-file?x=1)."},
        {"role": "user", "content": "Make a PowerPoint about the donors"},
        {"role": "assistant", "content": f"ACN and FHL [[S2]](/api/lpj-file?x=2).\n\n{ui._DECK_PENDING_TURN}"},
    ]
    chat, file = asyncio.run(ui.lpj_deck_from_chat(history))
    assert decks == [[("user", "Make a PowerPoint about the donors"), ("assistant", "ACN and FHL [S2].")]]
    assert chat[-1]["content"].startswith("ACN and FHL [[S2]]") and "📊 Your PowerPoint is ready" in chat[-1]["content"]
    assert file["value"].endswith("agentic_rag.pptx") and file["visible"]
    # the note stays out of the next question's history
    assert ui._lpj_history(chat)[-1]["answer"] == "ACN and FHL [S2]."


def test_a_request_without_a_topic_makes_the_deck_from_the_chat_so_far(decks):
    history = [{"role": "user", "content": "Who funded the bus?"}, {"role": "assistant", "content": "ACN [S1]."}]
    sent = list(ui.send_lpj_message("Make a PowerPoint of this", history))
    chat = sent[-1][0]
    assert chat[-1]["content"] == ui._DECK_PENDING_CHAT            # the service was not asked
    chat, file = asyncio.run(ui.lpj_deck_from_chat(chat))
    assert decks == [[("user", "Who funded the bus?"), ("assistant", "ACN [S1].")]]
    assert chat[-1]["content"].startswith("📊 Your PowerPoint is ready (this conversation)")


def test_no_deck_without_a_request_or_without_an_answer(decks):
    plain = [{"role": "user", "content": "Who funded the bus?"}, {"role": "assistant", "content": "ACN."}]
    assert asyncio.run(ui.lpj_deck_from_chat(plain)) == (ui.gr.update(), ui.gr.update())
    empty = [{"role": "user", "content": "Make a PowerPoint of this"},
             {"role": "assistant", "content": ui._DECK_PENDING_CHAT}]
    chat, file = asyncio.run(ui.lpj_deck_from_chat(empty))
    assert decks == [] and chat[-1]["content"].startswith("⚠️ There is no answer")

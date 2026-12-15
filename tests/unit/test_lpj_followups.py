"""Agentic RAG follow-ups: the chat's earlier question/answer pairs go to the LPJ service
(ui/gradio_app._lpj_history), which searches a follow-up with the previous question when it names
no project of its own and gives the model the earlier turns (RAG_LPJ/pipeline/lpj_rag/answer.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from docslides.ui import gradio_app as ui

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "RAG_LPJ" / "pipeline"))
from lpj_rag import answer as lpj


def test_the_ui_sends_the_last_question_answer_pairs_without_links_or_notes():
    history = [
        {"role": "user", "content": "How much did ACN approve for 23/00123?"},
        {"role": "assistant", "content": "EUR 40,000 [[S1]](/api/lpj-file?x=1)."},
        {"role": "user", "content": "Stopped one"},
        {"role": "assistant", "content": "_⏹ Stopped._"},
        {"role": "user", "content": "And when?"},
        {"role": "assistant", "content": "In March 2023 [[S2]](/api/lpj-file?x=2).\n\n⚠️ timeout"},
    ]
    assert ui._lpj_history(history) == [
        {"question": "How much did ACN approve for 23/00123?", "answer": "EUR 40,000 [S1]."},
        {"question": "And when?", "answer": "In March 2023 [S2]."},
    ]


def test_a_follow_up_naming_no_project_is_searched_with_the_previous_question():
    history = [{"question": "How much did ACN approve for 23/00123?", "answer": "EUR 40,000 [S1]."}]
    assert lpj.search_query("And its final report?", history) == (
        "How much did ACN approve for 23/00123?\nAnd its final report?")
    assert lpj.search_query("What about 22/00456?", history) == "What about 22/00456?"
    assert lpj.search_query("And its final report?", []) == "And its final report?"


def test_the_model_sees_the_last_turns_with_short_answers():
    history = [{"question": f"Q{i}", "answer": "A" * 5000} for i in range(5)]
    messages = lpj.history_messages(history)
    assert [m["content"] for m in messages if m["role"] == "user"] == ["Q2", "Q3", "Q4"]
    assert all(len(m["content"]) <= lpj.HISTORY_ANSWER_CHARS + 4 for m in messages)


def test_a_tool_missing_at_its_configured_path_is_found_on_path(tmp_path, monkeypatch):
    from lpj_rag import config as lpj_config

    present = tmp_path / "tesseract.exe"
    present.write_text("")
    cfg = {"paths": {"tesseract": str(present), "soffice": str(tmp_path / "missing.exe")}}
    assert lpj_config.tool(cfg, "tesseract") == str(present)

    monkeypatch.setattr(lpj_config.shutil, "which", lambda name: f"/opt/homebrew/bin/{name}")
    assert lpj_config.tool(cfg, "soffice") == "/opt/homebrew/bin/soffice"

    monkeypatch.setattr(lpj_config.shutil, "which", lambda name: None)
    monkeypatch.setattr(lpj_config, "_TOOL_FALLBACKS", {})
    assert lpj_config.tool(cfg, "soffice") == str(tmp_path / "missing.exe")

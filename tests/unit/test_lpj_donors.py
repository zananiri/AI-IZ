"""Agentic RAG donors: every project carries its donor (from its collection folder) and the other
funders its documents name, and "list all" / donor questions get the complete registry instead of
only the top excerpts (RAG_LPJ/pipeline/lpj_rag/build.py, answer.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "RAG_LPJ" / "pipeline"))
from lpj_rag import answer as lpj
from lpj_rag.build import donor_from_folder, donor_of, funders_mentioned, with_folder_donors

DONORS = {
    "by_collection": {"friends of the holy land|\\bfhl\\b": "FHL", "\\bacn\\b|aid to the church in need": "ACN"},
    "mentioned": {"ACN": ["aid to the church in need"], "Missio": ["missio"], "Caritas": ["caritas"]},
}


def test_the_collection_folder_names_the_donor():
    assert donor_of(["13. Friends of the Holy Land (FHL)/GA 100 21 Clinic"], DONORS) == "FHL"
    assert donor_of(["14. ACN pastoral projects/2023/Youth camp"], DONORS) == "ACN"
    assert donor_of(["15. Missio projects/2024/Bus"], DONORS) == "Missio"


@pytest.mark.parametrize("folder, donor", [
    ("15. Missio projects", "Missio"),
    ("16. Renovabis (REN)", "REN (Renovabis)"),
    ("Projects funded by Porticus", "Porticus"),
    ("14. ACN pastoral projects", "ACN"),
    ("17. Projects", None),
    ("(root)", None),
])
def test_a_folder_no_config_line_matches_names_its_donor(folder, donor):
    assert donor_from_folder(folder) == donor


def test_donors_read_from_folder_names_are_looked_for_in_documents_too():
    dcfg, derived = with_folder_donors(DONORS, ["14. ACN pastoral projects/A", "16. Renovabis (REN)/B", "(root)"])
    assert derived == ["REN (Renovabis)"]
    assert dcfg["mentioned"]["REN (Renovabis)"] == ["REN", "Renovabis"]
    assert sorted(funders_mentioned("A grant from Renovabis and Caritas.", dcfg)) == ["Caritas", "REN (Renovabis)"]
    assert funders_mentioned("A grant from Renovabis.", {**dcfg, "mentioned": {**dcfg["mentioned"],
                             "Renovabis": ["renovabis"]}}, exclude="REN (Renovabis)") == []


def test_funders_named_in_documents_are_whole_words_most_often_first_without_the_donor():
    text = "Caritas and Missio helped. Caritas again. The mission of Aid to the Church in Need."
    assert funders_mentioned(text, DONORS, exclude="ACN") == ["Caritas", "Missio"]
    assert funders_mentioned("our missionary work", DONORS) == []


@pytest.mark.parametrize("question, donor, listing", [
    ("List all donors", True, True),
    ("Who are the donors?", True, False),
    ("List all projects in Jordan", False, True),
    ("Who financed the bus?", True, False),
    ("Give me the financial report of GA 369 22", False, False),
    ("What are all the invoices for 23/00116?", False, False),
])
def test_donor_and_list_questions_are_recognised(question, donor, listing):
    assert bool(lpj.DONOR.search(question)) is donor
    assert bool(lpj.LISTING.search(question) and lpj.LISTED.search(question)) is listing


def test_the_registry_keeps_every_row_that_fits_and_says_when_it_cuts():
    df = pd.DataFrame({"title": [f"Project {i}" for i in range(50)], "donor": ["ACN"] * 50})
    whole = lpj.registry_block(df, 10_000)
    assert "all 50 projects" in whole and "Project 49" in whole
    cut = lpj.registry_block(df, 300)
    assert "of 50 projects" in cut and "Project 49" not in cut and len(cut) <= 300

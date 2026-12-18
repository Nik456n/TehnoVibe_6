"""Склейка «PDF -> пункты -> сборка» на учебных документах из data/synthetic."""
import pathlib

import pytest

import assemble
import pipeline

SYNTH = pathlib.Path("data") / "synthetic"
pytestmark = pytest.mark.skipif(not (SYNTH / "rules.pdf").exists(), reason="нет учебных PDF")


def test_document_from_pdf_has_what_assemble_needs():
    doc = pipeline.document_from_pdf(SYNTH / "rules.pdf", "synthetic_rules", "rules")
    assert doc["doc_id"] == "synthetic_rules" and doc["doc_role"] == "rules"
    assert doc["clauses"]
    for clause in doc["clauses"]:
        assert {"clause_id", "parent_id", "title", "text", "page", "refs"} <= set(clause)
    ids = {c["clause_id"] for c in doc["clauses"]}
    assert doc["to_extract"] and set(doc["to_extract"]) <= ids


def test_parsed_documents_go_through_assemble():
    rules = pipeline.document_from_pdf(SYNTH / "rules.pdf", "synthetic_rules", "rules")
    policy = pipeline.document_from_pdf(SYNTH / "client_policy.pdf", "synthetic_policy", "policy")
    result = assemble.assemble([policy, rules])
    assert result["policy"].rules == []
    assert result["other_notes"] == []


def test_wrong_role_is_rejected():
    with pytest.raises(ValueError):
        pipeline.document_from_pdf(SYNTH / "rules.pdf", "x", "unknown")

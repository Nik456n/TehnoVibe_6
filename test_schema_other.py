"""Контракт: виды правил, запись «прочее» и схема ответа нейросети согласованы."""
import typing

import pytest
from pydantic import ValidationError

import batch_extract
import schema


def test_rule_kinds_match_rule_model():
    assert tuple(typing.get_args(schema.Rule.model_fields["kind"].annotation)) == schema.RULE_KINDS


def test_other_is_a_draft_kind_but_not_a_rule_kind():
    assert "other" in schema.DRAFT_KINDS and "other" not in schema.RULE_KINDS


def test_rule_with_kind_other_is_rejected():
    source = schema.Source(doc_id="d", doc_role="rules", clause_id="1", page=1, quote="достаточно длинная цитата")
    with pytest.raises(ValidationError):
        schema.Rule(rule_id="r", kind="other", events=["theft"], source=source)


def test_other_topics_match_model():
    annotation = schema.OtherNote.model_fields["topic"].annotation
    assert typing.get_args(annotation) == (schema.OtherTopic, type(None))
    assert schema.OTHER_TOPICS == ("deductible", "contract_condition", "premium_refund", "obligation")


def test_other_note_is_strict():
    source = schema.Source(doc_id="d", doc_role="rules", clause_id="1", page=1, quote="достаточно длинная цитата")
    schema.OtherNote(note_id="n", source=source)
    with pytest.raises(ValidationError):
        schema.OtherNote(note_id="n", source=source, лишнее=1)


def test_extraction_contract_follows_schema():
    contract, extraction = batch_extract.build_contract()
    item = contract["properties"]["rules"]["items"]["properties"]
    assert tuple(item["kind"]["enum"]) == schema.DRAFT_KINDS
    assert set(item["topic"]["enum"]) == {"", *schema.OTHER_TOPICS}
    assert "topic" not in contract["properties"]["rules"]["items"]["required"]


def test_extraction_model_literals_follow_schema():
    _, extraction = batch_extract.build_contract()
    rule_type = typing.get_args(extraction.model_fields["rules"].annotation)[0]
    assert typing.get_args(rule_type.model_fields["kind"].annotation) == schema.DRAFT_KINDS
    assert typing.get_args(rule_type.model_fields["topic"].annotation) == ("", *schema.OTHER_TOPICS)


def test_extraction_accepts_other_and_old_answers_without_topic():
    _, extraction = batch_extract.build_contract()
    old = {"rules": [{"kind": "exclusion", "events": ["theft"], "when": [], "unparsed_condition": "x", "quote": "q"}]}
    new = {"rules": [{"kind": "other", "events": ["theft"], "when": [], "unparsed_condition": "",
                      "quote": "q", "topic": "deductible"}]}
    assert extraction.model_validate(old).rules[0].topic == ""
    assert extraction.model_validate(new).rules[0].kind == "other"

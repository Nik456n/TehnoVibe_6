"""Тесты объяснителя (explain.py) на mock_policy.json и демо-данных АО «СеверПолис»."""
import pathlib

import explain
import pipeline
from schema import Event, PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOCK_MODEL = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
DEMO_DIR = ROOT / "demo_data" / "severpolis"


def _iter_document_phrases(exp: dict):
    if exp["selected_events"]["found"]:
        yield exp["selected_events"]
    for ded in exp["deductibles"]:
        if ded["found"]:
            yield ded
    for ev_block in exp["events"].values():
        for bucket in ("when_covered", "when_not_covered", "carve_backs", "check_yourself"):
            for item in ev_block[bucket]:
                if item["found"]:
                    yield item


def test_explain_mock_policy_every_document_phrase_has_citation():
    exp = explain.explain(MOCK_MODEL)
    assert exp["selected_events"]["found"] is True
    assert exp["sum_insured"]["found"] is True
    assert "2 000 000" in exp["sum_insured"]["text"]
    assert len(exp["deductibles"]) == 2

    phrases = list(_iter_document_phrases(exp))
    assert len(phrases) > 0
    for item in phrases:
        assert item["citations"], item["text"]
        for cit in item["citations"]:
            assert cit["clause_id"]
            assert cit["page"] >= 1
            assert len(cit["quote"]) >= 10

    fire_block = exp["events"]["fire"]
    assert fire_block["selected"] is False
    assert "не выбран" in fire_block["when_not_covered"][0]["text"].lower()

    theft_block = exp["events"]["theft"]
    assert len(theft_block["carve_backs"]) == 1
    assert "4.3.1.1" in theft_block["carve_backs"][0]["text"]

    natural_block = exp["events"]["natural"]
    assert any("умышленный въезд в водоём" in item["text"] for item in natural_block["check_yourself"])


def test_explain_demo_severpolis_through_pipeline():
    res = pipeline.analyze(DEMO_DIR)
    exp = res["explanation"]
    assert exp is not None
    assert exp["insurer"] == "АО «СеверПолис»"
    assert set(exp["events"]) == {e.value for e in Event}

    phrases = list(_iter_document_phrases(exp))
    assert len(phrases) > 0
    for item in phrases:
        assert item["citations"], item["text"]
        assert f"п. {item['citations'][0]['clause_id']}" in item["text"]

    # В СеверПолисе для угнанных/третьих лиц/пожара/стихии есть проверка водителя по умолчанию
    assert any("по умолчанию" in c["text"].lower() for c in exp["events"]["theft"]["check_yourself"])


def test_explain_missing_fields_say_not_found_without_guessing():
    empty_model = PolicyModel(insurer="Тест", synthetic=True, rules=[])
    exp = explain.explain(empty_model)
    assert exp["selected_events"]["found"] is False
    assert "в полисе не нашли" in exp["selected_events"]["text"].lower()
    assert exp["sum_insured"]["found"] is False
    assert "в полисе не нашли" in exp["sum_insured"]["text"].lower()
    assert exp["deductibles"][0]["found"] is False
    assert "в полисе не нашли" in exp["deductibles"][0]["text"].lower()
    for ev_block in exp["events"].values():
        assert ev_block["selected"] is None
        assert ev_block["when_covered"][0]["found"] is False
        assert "не нашли" in ev_block["when_covered"][0]["text"].lower()


def test_explain_respects_overrides_and_unverified_quotes():
    data = MOCK_MODEL.model_dump(mode="json")
    data["rules"].append({
        "rule_id": "ex_driver_policy",
        "kind": "exclusion",
        "events": ["road_accident"],
        "when": [{"fact": "driver_has_license", "equals": False}],
        "overrides": "ex_driver",
        "source": {
            "doc_id": "mock_policy",
            "doc_role": "policy",
            "clause_id": "2.9",
            "page": 2,
            "quote": "По полису допускается любой водитель при наличии действующего ВУ.",
        },
        "quote_verified": False,
    })
    model = PolicyModel.model_validate(data)
    exp = explain.explain(model)
    road = exp["events"]["road_accident"]
    clauses = {c["clause_id"] for c in road["when_not_covered"]}
    assert "4.2.3" not in clauses
    assert "2.9" in clauses
    assert any("цитата не подтверждена дословно" in c["text"] for c in road["check_yourself"])

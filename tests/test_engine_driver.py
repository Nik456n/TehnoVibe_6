"""Не ДТП и о водителе ничего не сказано: не спрашиваем, но показываем как условие."""
import pathlib

import pytest

import engine
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
SOURCE = {"doc_id": "mock_rules", "doc_role": "rules", "clause_id": "5.2", "page": 2,
          "quote": "Не является страховым случаем событие, произошедшее при нарушении за рулём."}
ANY = ["road_accident", "theft", "natural", "third_party", "fire"]
DRIVER_FACTS = ["driver_has_license", "driver_intoxicated", "driver_listed"]
VIOLATIONS = {"driver_intoxicated": True, "driver_listed": False, "driver_has_license": False}
# Остальное, что нужно учебному полису, чтобы по событию не оставалось вопросов.
OTHER_FACTS = {
    "theft": {"keys_or_docs_left_in_car": False},
    "natural": {},
    "third_party": {"authority_certificate": True},
}


def exclusion(rule_id, fact, equals, events=ANY):
    return {"rule_id": rule_id, "kind": "exclusion", "events": list(events),
            "when": [{"fact": fact, "equals": equals}], "source": SOURCE}


def driver_model(*extra):
    data = BASE.model_dump(mode="json")
    data["rules"] = [r for r in data["rules"] if not any(c["fact"] in VIOLATIONS for c in r["when"])]
    data["rules"] += [exclusion("ex_" + fact, fact, value) for fact, value in VIOLATIONS.items()]
    data["rules"] += list(extra)
    return PolicyModel.model_validate(data)


@pytest.mark.parametrize("event", OTHER_FACTS)
def test_driver_is_not_asked_outside_road_accident(event):
    got = engine.evaluate(driver_model(), event, OTHER_FACTS[event])
    assert got["verdict"] == "covered"
    assert got["missing_facts"] == []
    assert got["assumed_facts"] == DRIVER_FACTS
    assert {"ex_" + fact for fact in VIOLATIONS} <= set(got["caveat_rules"])
    assert SOURCE["quote"] in [c["quote"] for c in got["citations"]]


def test_driver_is_still_asked_after_road_accident():
    got = engine.evaluate(driver_model(), "road_accident", {})
    assert got["verdict"] == "depends"
    assert set(DRIVER_FACTS) <= set(got["missing_facts"])
    assert got["assumed_facts"] == []


@pytest.mark.parametrize("fact", VIOLATIONS)
@pytest.mark.parametrize("event", OTHER_FACTS)
def test_stated_violation_still_blocks(event, fact):
    got = engine.evaluate(driver_model(), event, {**OTHER_FACTS[event], fact: VIOLATIONS[fact]})
    assert got["verdict"] == "not_covered"


def test_stated_facts_are_not_listed_as_assumed():
    facts = {fact: not value for fact, value in VIOLATIONS.items()}
    got = engine.evaluate(driver_model(), "natural", facts)
    assert got["verdict"] == "covered"
    assert got["assumed_facts"] == []


def test_default_value_never_refuses_by_itself():
    odd = exclusion("ex_listed_theft", "driver_listed", True, events=["theft"])
    got = engine.evaluate(driver_model(odd), "theft", OTHER_FACTS["theft"])
    assert got["verdict"] == "depends"
    assert got["missing_facts"] == ["driver_listed"]
    assert "driver_listed" not in got["assumed_facts"]


def test_nothing_is_shown_when_no_rule_mentions_the_driver():
    got = engine.evaluate(BASE, "natural", {})
    assert got["verdict"] == "covered"
    assert got["assumed_facts"] == []

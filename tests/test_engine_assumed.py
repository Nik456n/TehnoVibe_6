"""Умысел: пользователя о нём не спрашиваем, пока не сказано иное, считаем, что его не было."""
import pathlib

import pytest

import engine
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
QUOTE = "Не является страховым случаем умышленное повреждение ТС страхователем."
SOURCE = {"doc_id": "mock_rules", "doc_role": "rules", "clause_id": "4.1.1", "page": 6, "quote": QUOTE}
DRIVER_OK = {"driver_listed": True, "driver_intoxicated": False}
INTENT = {"fact": "intentional_damage", "equals": True}
NO_INTENT = {"fact": "intentional_damage", "equals": False}


def model_with(*extra, **changes):
    data = BASE.model_dump(mode="json")
    data["rules"].extend({"source": SOURCE, **rule} for rule in extra)
    data.update(changes)
    return PolicyModel.model_validate(data)


def exclusion(*when, events=("road_accident",), **extra):
    return {"rule_id": "ex_intent", "kind": "exclusion", "events": list(events),
            "when": list(when or [INTENT]), **extra}


def quotes(result):
    return [c["quote"] for c in result["citations"]]


@pytest.mark.parametrize("extra_facts", [{}, {"intentional_damage": None}])
def test_unstated_intent_is_not_asked_but_shown_as_condition(extra_facts):
    got = engine.evaluate(model_with(exclusion()), "road_accident", {**DRIVER_OK, **extra_facts}, 100000)
    assert got["verdict"] == "covered"
    assert got["missing_facts"] == []
    assert got["assumed_facts"] == ["intentional_damage"]
    assert got["caveat_rules"] == ["ex_intent"]
    assert QUOTE in quotes(got)
    assert got["payout_rub"] == 85000


def test_stated_intent_means_not_covered():
    got = engine.evaluate(model_with(exclusion()), "road_accident", {**DRIVER_OK, "intentional_damage": True})
    assert got["verdict"] == "not_covered"
    assert got["assumed_facts"] == []
    assert QUOTE in quotes(got)


def test_stated_absence_of_intent_needs_no_condition():
    got = engine.evaluate(model_with(exclusion()), "road_accident", {**DRIVER_OK, "intentional_damage": False})
    assert got["verdict"] == "covered"
    assert got["assumed_facts"] == []
    assert got["caveat_rules"] == []


def test_other_unknown_facts_still_give_depends():
    got = engine.evaluate(model_with(exclusion()), "road_accident", {"driver_listed": True})
    assert got["verdict"] == "depends"
    assert got["missing_facts"] == ["driver_intoxicated"]
    assert got["assumed_facts"] == ["intentional_damage"]
    assert "ex_intent" in got["caveat_rules"]


def test_coverage_that_requires_no_intent_is_not_asked():
    cov = {"rule_id": "cov_fire", "kind": "coverage", "events": ["fire"], "when": [NO_INTENT]}
    data = model_with(cov).model_dump(mode="json")
    data["rules"] = [r for r in data["rules"] if r["rule_id"] != "cov_main"]
    data["selected_events"].append("fire")
    model = PolicyModel.model_validate(data)
    got = engine.evaluate(model, "fire", {})
    assert got["verdict"] == "covered"
    assert got["caveat_rules"] == ["cov_fire"]
    assert got["assumed_facts"] == ["intentional_damage"]
    assert engine.evaluate(model, "fire", {"intentional_damage": True})["verdict"] == "not_covered"


def test_second_condition_of_intent_rule_is_not_asked():
    """«Умысел И такси»: пока умысла не было, спрашивать про такси из-за этого правила незачем."""
    model = model_with(exclusion(INTENT, {"fact": "used_as_taxi", "equals": True}))
    got = engine.evaluate(model, "road_accident", DRIVER_OK)
    assert got["verdict"] == "covered"
    assert got["missing_facts"] == []
    assert got["caveat_rules"] == ["ex_intent"]


def test_rule_already_ruled_out_by_known_fact_is_not_shown():
    model = model_with(exclusion(INTENT, {"fact": "used_as_taxi", "equals": True}))
    got = engine.evaluate(model, "road_accident", {**DRIVER_OK, "used_as_taxi": False})
    assert got["caveat_rules"] == []
    assert got["assumed_facts"] == []


def test_intent_rule_with_unparsed_part_appears_once():
    model = model_with(exclusion(unparsed_condition="кроме невозврата из аренды"))
    got = engine.evaluate(model, "road_accident", DRIVER_OK)
    assert got["verdict"] == "covered"
    assert got["caveat_rules"] == ["ex_intent"]
    assert quotes(got).count(QUOTE) == 1


def test_rule_for_another_event_is_not_shown():
    got = engine.evaluate(model_with(exclusion(events=("natural",))), "road_accident", DRIVER_OK)
    assert got["caveat_rules"] == []
    assert got["assumed_facts"] == []


def test_policy_without_intent_rules_has_no_extra_condition():
    got = engine.evaluate(BASE, "road_accident", DRIVER_OK)
    assert got["verdict"] == "covered"
    assert got["assumed_facts"] == []


@pytest.mark.parametrize("model, event, facts", [
    (model_with(selected_events=None, selected_events_source=None), "road_accident", {}),
    (BASE, "fire", {}),
    (model_with(exclusion()), "road_accident", {"driver_listed": False}),
])
def test_key_is_present_in_every_kind_of_answer(model, event, facts):
    got = engine.evaluate(model, event, facts)
    assert got["assumed_facts"] == []

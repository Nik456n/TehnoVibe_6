"""Дополнительные модульные тесты для engine.py: цитаты, overrides, франшизы и граничные случаи."""
import json
import pathlib

import pytest

import engine
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
CASES = json.loads((ROOT / "tests" / "fixtures" / "engine_cases.json").read_text(encoding="utf-8"))


def _clone_model_data() -> dict:
    return MODEL.model_dump(mode="json")


@pytest.mark.parametrize("case", CASES, ids=[f"citations_case{c['id']}" for c in CASES])
def test_cases_have_valid_citations(case):
    got = engine.evaluate(MODEL, case["event"], case["facts"], case["loss_rub"])
    assert "citations" in got and isinstance(got["citations"], list)
    assert "trace" in got and isinstance(got["trace"], list)
    if got["verdict"] in ("covered", "not_covered", "depends"):
        assert len(got["citations"]) >= 1
        for citation in got["citations"]:
            assert citation["clause_id"]
            assert citation["page"] >= 1
            assert len(citation["quote"]) >= 10


def test_no_data_when_selected_events_missing():
    data = _clone_model_data()
    data["selected_events"] = None
    data["selected_events_source"] = None
    model = PolicyModel.model_validate(data)

    got = engine.evaluate(model, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, 50000)
    assert got["verdict"] == "no_data"
    assert got["payout_rub"] is None


def test_no_data_when_no_coverage_rule_for_selected_event():
    data = _clone_model_data()
    data["selected_events"].append("fire")
    for rule in data["rules"]:
        if rule["rule_id"] == "cov_main":
            rule["events"] = [e for e in rule["events"] if e != "fire"]
    model = PolicyModel.model_validate(data)

    got = engine.evaluate(model, "fire", {}, 100000)
    assert got["verdict"] == "no_data"
    assert got["payout_rub"] is None


def test_overrides_replaces_old_exclusion():
    data = _clone_model_data()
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
            "quote": "По полису допускается любой водитель с действующим ВУ.",
        },
        "quote_verified": True,
    })
    model = PolicyModel.model_validate(data)

    got = engine.evaluate(
        model,
        "road_accident",
        {"driver_listed": False, "driver_intoxicated": False, "driver_has_license": True},
        100000,
    )
    assert got["verdict"] == "covered"
    assert got["payout_rub"] == 85000


def test_payout_percent_deductible_and_zero_deductibles():
    data = _clone_model_data()
    data["deductibles"] = [
        {
            "kind": "unconditional",
            "percent_of_sum": 5,
            "events": ["road_accident"],
            "source": {
                "doc_id": "mock_policy",
                "doc_role": "policy",
                "clause_id": "2.4",
                "page": 1,
                "quote": "Безусловная франшиза по ДТП: 5% от страховой суммы.",
            },
        }
    ]
    model = PolicyModel.model_validate(data)

    # 5% от 2_000_000 = 100_000; 250_000 - 100_000 = 150_000
    got = engine.evaluate(model, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, 250000)
    assert got["verdict"] == "covered"
    assert got["payout_rub"] == 150000

    # Для natural нет франшиз и нет запретов, кроме ex_water (caveat) -> выплата равна убытку
    got_nat = engine.evaluate(model, "natural", {}, 50000)
    assert got_nat["verdict"] == "covered"
    assert got_nat["caveat_rules"] == ["ex_water"]
    assert got_nat["payout_rub"] == 50000


def test_payout_null_for_two_deductibles_or_percent_without_sum():
    data = _clone_model_data()
    data["deductibles"].append({
        "kind": "conditional",
        "amount_rub": 5000,
        "events": ["road_accident"],
        "source": {
            "doc_id": "mock_policy",
            "doc_role": "policy",
            "clause_id": "2.6",
            "page": 1,
            "quote": "Дополнительная условная франшиза по ДТП: 5 000 рублей.",
        },
    })
    model_two_ded = PolicyModel.model_validate(data)
    got = engine.evaluate(model_two_ded, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, 100000)
    assert got["verdict"] == "covered"
    assert got["payout_rub"] is None

    data_pct = _clone_model_data()
    data_pct["sum_insured_rub"] = None
    data_pct["deductibles"] = [{
        "kind": "unconditional",
        "percent_of_sum": 5,
        "events": ["road_accident"],
        "source": {
            "doc_id": "mock_policy",
            "doc_role": "policy",
            "clause_id": "2.4",
            "page": 1,
            "quote": "Безусловная франшиза по ДТП: 5% от страховой суммы.",
        },
    }]
    model_no_sum = PolicyModel.model_validate(data_pct)
    got_no_sum = engine.evaluate(model_no_sum, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, 100000)
    assert got_no_sum["verdict"] == "covered"
    assert got_no_sum["payout_rub"] is None


def test_payout_at_exact_sum_insured():
    got = engine.evaluate(
        MODEL,
        "road_accident",
        {"driver_listed": True, "driver_intoxicated": False},
        2000000,
    )
    assert got["verdict"] == "covered"
    assert got["payout_rub"] == 1985000


def test_carve_back_true_cancels_unknown_and_unverifiable_exclusion():
    # Неизвестно, оставлены ли ключи в машине, но грабёж уже подтверждён -> покрывается.
    got = engine.evaluate(MODEL, "theft", {"keys_taken_by_robbery": True}, None)
    assert got["verdict"] == "covered"
    assert got["missing_facts"] == []

    # Запрет с unparsed_condition, но сработала оговорка -> покрывается без caveat_rules.
    data = _clone_model_data()
    ex_water = next(r for r in data["rules"] if r["rule_id"] == "ex_water")
    data["rules"].append({
        "rule_id": "cb_water_cert",
        "kind": "carve_back",
        "events": ["natural"],
        "cancels": "ex_water",
        "when": [{"fact": "authority_certificate", "equals": True}],
        "source": {**ex_water["source"], "clause_id": "4.4.2.1", "quote": "За исключением случаев при наличии справки компетентных органов."},
        "quote_verified": True,
    })
    model = PolicyModel.model_validate(data)
    got_water = engine.evaluate(model, "natural", {"authority_certificate": True}, 40000)
    assert got_water["verdict"] == "covered"
    assert got_water["caveat_rules"] == []
    assert got_water["payout_rub"] == 40000


def test_multiple_missing_facts_sorted_and_none_fact_ignored():
    got = engine.evaluate(
        MODEL,
        "road_accident",
        {"driver_listed": None, "driver_intoxicated": None},
        100000,
    )
    assert got["verdict"] == "depends"
    assert got["missing_facts"] == ["driver_intoxicated", "driver_listed"]
    assert got["payout_rub"] is None


def test_blocking_exclusion_wins_over_unverifiable_carve_back():
    data = _clone_model_data()
    exclusion = next(r for r in data["rules"] if r["rule_id"] == "ex_driver")
    data["rules"].append({
        "rule_id": "cb_evacuation",
        "kind": "carve_back",
        "events": ["road_accident"],
        "cancels": "ex_driver",
        "unparsed_condition": "эвакуация транспортного средства",
        "source": {**exclusion["source"], "clause_id": "4.2.3.1",
                   "quote": "За исключением случаев эвакуации транспортного средства."},
        "quote_verified": True,
    })
    model = PolicyModel.model_validate(data)

    # ex_driver -> depends (cb_evacuation), но ex_alcohol -> точно not_covered
    got = engine.evaluate(model, "road_accident", {"driver_listed": False, "driver_intoxicated": True}, 100000)
    assert got["verdict"] == "not_covered"
    assert got["missing_facts"] == []
    assert got["caveat_rules"] == []
    assert got["payout_rub"] is None


def test_coverage_rule_with_conditions():
    data = _clone_model_data()
    for rule in data["rules"]:
        if rule["rule_id"] == "cov_main":
            rule["when"] = [{"fact": "authority_certificate", "equals": True}]
    model = PolicyModel.model_validate(data)

    got_dep = engine.evaluate(model, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, 100000)
    assert got_dep["verdict"] == "depends"
    assert got_dep["missing_facts"] == ["authority_certificate"]
    assert len(got_dep["citations"]) >= 1

    got_no = engine.evaluate(
        model,
        "road_accident",
        {"driver_listed": True, "driver_intoxicated": False, "authority_certificate": False},
        100000,
    )
    assert got_no["verdict"] == "not_covered"
    assert got_no["payout_rub"] is None
    assert len(got_no["citations"]) >= 1


def test_negative_loss_raises():
    with pytest.raises(ValueError):
        engine.evaluate(MODEL, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, -1)

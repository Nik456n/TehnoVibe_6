"""Проверки по итогам ревью engine.py: замены пунктов, цитаты, входные данные, сумма."""
import pathlib

import pytest

import engine
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
SOURCE = {"doc_id": "mock_policy", "doc_role": "policy", "clause_id": "2.9", "page": 2,
          "quote": "Учебный пункт полиса для проверки замены."}
DRIVER_OK = {"driver_listed": True, "driver_intoxicated": False}


def test_override_works_only_for_its_own_events():
    """Пункт полиса заменил запрет только для ДТП: для стихии старый запрет остаётся."""
    data = MODEL.model_dump(mode="json")
    data["rules"].append({"rule_id": "ex_license", "kind": "exclusion",
                          "events": ["road_accident", "natural"],
                          "when": [{"fact": "driver_has_license", "equals": False}], "source": SOURCE})
    data["rules"].append({"rule_id": "policy_license", "kind": "exclusion", "events": ["road_accident"],
                          "when": [{"fact": "used_as_taxi", "equals": True}],
                          "overrides": "ex_license", "source": SOURCE})
    model = PolicyModel.model_validate(data)
    got = engine.evaluate(model, "natural", {"driver_has_license": False}, 100000)
    assert got["verdict"] == "not_covered"


@pytest.mark.parametrize("facts", [
    {"keys_or_docs_left_in_car": True, "keys_taken_by_robbery": "false"},
    {"keys_or_docs_left_in_car": 1},
    {"driver_drunk": True},
], ids=["string_instead_of_bool", "number_instead_of_bool", "unknown_fact_name"])
def test_bad_facts_are_rejected(facts):
    """Строка "false" не должна превращаться в «да», опечатка не должна теряться."""
    with pytest.raises(ValueError):
        engine.evaluate(MODEL, "theft", facts, None)


def test_no_payout_when_sum_insured_unknown():
    data = MODEL.model_dump(mode="json")
    data["sum_insured_rub"] = None
    model = PolicyModel.model_validate(data)
    got = engine.evaluate(model, "road_accident", DRIVER_OK, 50_000_000)
    assert got["verdict"] == "covered"
    assert got["payout_rub"] is None


def test_depends_on_carve_back_also_cites_the_exclusion():
    """Пользователь должен видеть и запрет, и оговорку к нему."""
    got = engine.evaluate(MODEL, "theft", {"keys_or_docs_left_in_car": True}, None)
    assert got["verdict"] == "depends"
    assert {"ex_keys", "cb_robbery"} <= {c["rule_id"] for c in got["citations"]}


def test_empty_condition_string_is_not_a_condition():
    """Нейросеть присылает "" вместо «условия нет»: запрет должен остаться запретом."""
    data = MODEL.model_dump(mode="json")
    next(r for r in data["rules"] if r["rule_id"] == "ex_driver")["unparsed_condition"] = ""
    model = PolicyModel.model_validate(data)
    got = engine.evaluate(model, "road_accident", {"driver_listed": False, "driver_intoxicated": False}, 100000)
    assert got["verdict"] == "not_covered"

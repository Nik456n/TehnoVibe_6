"""Приёмочные тесты движка (задание разработчика 2). Запуск: pytest -q

Нужен модуль engine.py с функцией
    evaluate(model: PolicyModel, event: str, facts: dict[str, bool], loss_rub: float | None) -> dict
Обязательные ключи ответа: verdict, missing_facts (отсортирован), caveat_rules, payout_rub.
Остальные ключи (цитаты, трассировка) можно добавлять свободно.
Пока engine.py нет, тесты помечаются как пропущенные (всего 16).
"""
import json
import pathlib

import pytest

from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
CASES = json.loads((ROOT / "tests" / "fixtures" / "engine_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[f"case{c['id']}" for c in CASES])
def test_case(case):
    engine = pytest.importorskip("engine")
    got = engine.evaluate(MODEL, case["event"], case["facts"], case["loss_rub"])
    expected = case["expected"]
    assert {key: got[key] for key in expected} == expected, case["name"]


def test_unverifiable_carve_back():
    """Оговорку, условие которой программа проверить не может, нельзя молча применить или отбросить."""
    engine = pytest.importorskip("engine")
    data = MODEL.model_dump(mode="json")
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

    got = engine.evaluate(model, "road_accident", {"driver_listed": False, "driver_intoxicated": False}, 100000)
    assert got["verdict"] == "depends"
    assert got["missing_facts"] == []
    assert got["caveat_rules"] == ["cb_evacuation"]  # чтобы экран мог показать, от чего зависит
    assert got["payout_rub"] is None

    # Запрет не сработал — оговорка ни на что не влияет и не показывается.
    got = engine.evaluate(model, "road_accident", {"driver_listed": True, "driver_intoxicated": False}, 100000)
    assert got["verdict"] == "covered"
    assert got["caveat_rules"] == []

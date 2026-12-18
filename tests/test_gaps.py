"""Тесты поиска «дыр» (gaps.py) на mock_policy.json, демо-полисе и сравнении с рынком."""
import pathlib
from collections import Counter

import gaps
import pipeline
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOCK_MODEL = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
DEMO_DIR = ROOT / "demo_data" / "severpolis"


def test_find_gaps_on_mock_policy_exact_counts():
    items = gaps.find_gaps(MOCK_MODEL)
    assert len(items) == 9
    for item in items:
        assert set(item) == {"id", "title", "status", "citations", "market"}
        assert item["status"] in ("gap", "ok", "no_data")

    counts = Counter(item["status"] for item in items)
    assert counts["gap"] == 4
    assert counts["ok"] == 5
    assert counts["no_data"] == 0

    by_id = {item["id"]: item for item in items}
    assert by_id["risk_road_accident"]["status"] == "ok"
    assert by_id["risk_theft"]["status"] == "ok"
    assert by_id["risk_natural"]["status"] == "ok"
    assert by_id["risk_third_party"]["status"] == "ok"
    assert by_id["risk_fire"]["status"] == "gap"
    assert by_id["deductible"]["status"] == "gap"
    assert by_id["keys_robbery"]["status"] == "ok"
    assert by_id["certificate"]["status"] == "gap"
    assert by_id["unlisted_driver"]["status"] == "gap"


def test_find_gaps_respects_overrides_and_keys_without_robbery():
    data = MOCK_MODEL.model_dump(mode="json")
    # Убираем cb_robbery и заменяем ex_driver правилом без driver_listed
    data["rules"] = [r for r in data["rules"] if r["rule_id"] != "cb_robbery"]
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
            "quote": "По полису допускается любой водитель при наличии прав.",
        },
        "quote_verified": True,
    })
    model = PolicyModel.model_validate(data)
    by_id = {item["id"]: item for item in gaps.find_gaps(model)}
    assert by_id["keys_robbery"]["status"] == "gap"
    assert by_id["unlisted_driver"]["status"] == "no_data"


def test_find_gaps_unknown_selected_events_and_no_data():
    empty_model = PolicyModel(insurer="Пустой", synthetic=True, rules=[])
    items = gaps.find_gaps(empty_model)
    assert all(item["status"] == "no_data" for item in items)


def test_find_gaps_certificate_ok_when_coverage_has_no_certificate_requirement():
    data = MOCK_MODEL.model_dump(mode="json")
    data["rules"] = [r for r in data["rules"] if r["rule_id"] != "ex_certificate"]
    model = PolicyModel.model_validate(data)
    by_id = {item["id"]: item for item in gaps.find_gaps(model)}
    assert by_id["certificate"]["status"] == "ok"


def test_find_gaps_market_comparison():
    # Выдуманные правила конкурента держим только в тестах
    competitor = PolicyModel.model_validate({
        "insurer": "Конкурент-Страх",
        "synthetic": True,
        "rules": [
            {
                "rule_id": "m_ex_driver",
                "kind": "exclusion",
                "events": ["road_accident"],
                "when": [{"fact": "driver_listed", "equals": False}],
                "source": {
                    "doc_id": "comp_rules",
                    "doc_role": "rules",
                    "clause_id": "7.1",
                    "page": 11,
                    "quote": "Не покрывается ущерб, если за рулём не вписанный водитель.",
                },
                "quote_verified": True,
            },
            {
                "rule_id": "m_cb_evac",
                "kind": "carve_back",
                "events": ["road_accident"],
                "cancels": "m_ex_driver",
                "unparsed_condition": "эвакуация транспортного средства",
                "source": {
                    "doc_id": "comp_rules",
                    "doc_role": "rules",
                    "clause_id": "7.1.1",
                    "page": 11,
                    "quote": "За исключением случаев эвакуации транспортного средства.",
                },
                "quote_verified": True,
            },
            {
                "rule_id": "m_ex_keys",
                "kind": "exclusion",
                "events": ["theft"],
                "when": [{"fact": "keys_or_docs_left_in_car", "equals": True}],
                "source": {
                    "doc_id": "comp_rules",
                    "doc_role": "rules",
                    "clause_id": "7.2",
                    "page": 12,
                    "quote": "Не покрывается хищение с оставленными в машине ключами.",
                },
                "quote_verified": True,
            },
            {
                # Эта оговорка у клиента уже есть (cb_robbery), не должна дублироваться в market gap
                "rule_id": "m_cb_robbery",
                "kind": "carve_back",
                "events": ["theft"],
                "cancels": "m_ex_keys",
                "when": [{"fact": "keys_taken_by_robbery", "equals": True}],
                "source": {
                    "doc_id": "comp_rules",
                    "doc_role": "rules",
                    "clause_id": "7.2.1",
                    "page": 12,
                    "quote": "За исключением хищения ключей путём грабежа или разбоя.",
                },
                "quote_verified": True,
            },
        ],
    })

    items = gaps.find_gaps(MOCK_MODEL, market_models=[competitor])
    market_items = [item for item in items if item["id"].startswith("market_")]
    assert len(market_items) == 1
    m_item = market_items[0]
    assert m_item["status"] == "gap"
    assert "у них есть, у вас не нашли" in m_item["title"].lower()
    assert m_item["market"][0]["insurer"] == "Конкурент-Страх"
    assert m_item["market"][0]["clause_id"] == "7.1.1"
    assert "эвакуации" in m_item["market"][0]["quote"]


def test_find_gaps_wired_into_pipeline():
    res = pipeline.analyze(DEMO_DIR)
    by_id = {item["id"]: item for item in res["gaps"]}
    assert by_id["keys_robbery"]["status"] == "ok"
    assert by_id["certificate"]["status"] == "gap"
    assert by_id["unlisted_driver"]["status"] == "gap"


def _mock_without_keys_rules() -> dict:
    data = MOCK_MODEL.model_dump(mode="json")
    data["rules"] = [r for r in data["rules"] if r["rule_id"] not in ("ex_keys", "cb_robbery")]
    return data


def test_keys_check_sees_coverage_condition_written_instead_of_exclusion():
    # У СОГАЗ правило записано не запретом, а условием покрытия: «кража — страховой случай, если ключей в машине нет».
    data = _mock_without_keys_rules()
    data["rules"].append({
        "rule_id": "cov_theft_no_keys",
        "kind": "coverage",
        "events": ["theft"],
        "when": [{"fact": "keys_or_docs_left_in_car", "equals": False}],
        "source": {
            "doc_id": "mock_policy",
            "doc_role": "policy",
            "clause_id": "3.2.2",
            "page": 3,
            "quote": "Страховым случаем является кража при отсутствии в машине ключей и документов.",
        },
        "quote_verified": True,
    })
    by_id = {item["id"]: item for item in gaps.find_gaps(PolicyModel.model_validate(data))}
    item = by_id["keys_robbery"]
    assert item["status"] == "gap"
    assert [c["rule_id"] for c in item["citations"]] == ["cov_theft_no_keys"]
    assert "ключи" in item["title"]


def test_keys_check_without_any_keys_rule_stays_no_data():
    by_id = {item["id"]: item for item in gaps.find_gaps(PolicyModel.model_validate(_mock_without_keys_rules()))}
    assert by_id["keys_robbery"]["status"] == "no_data"
    assert by_id["keys_robbery"]["citations"] == []

"""Автотесты для сборки канонической модели полиса (assemble.py)."""
import json
import pathlib

import assemble
import engine
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "tests" / "fixtures" / "engine_cases.json").read_text(encoding="utf-8"))


def _make_mock_documents():
    """Учебные пункты от парсера (№1) и черновики правил (№2), соответствующие mock_policy.json."""
    policy_doc = {
        "doc_id": "mock_policy",
        "doc_role": "policy",
        "clauses": [
            {
                "clause_id": "2.1",
                "parent_id": "2",
                "title": "Риски",
                "text": "Застрахованные риски: ДТП, хищение, стихийные явления, действия третьих лиц.",
                "page": 1,
                "refs": [],
            },
            {
                "clause_id": "2.4",
                "parent_id": "2",
                "title": "Франшиза ДТП",
                "text": "Безусловная франшиза по риску ДТП: 15 000 рублей.",
                "page": 1,
                "refs": [],
            },
            {
                "clause_id": "2.5",
                "parent_id": "2",
                "title": "Франшиза ПДТЛ",
                "text": "Условная франшиза по риску действий третьих лиц: 30 000 рублей.",
                "page": 1,
                "refs": [],
            },
        ],
        "rule_drafts": {},
    }

    rules_doc = {
        "doc_id": "mock_rules",
        "doc_role": "rules",
        "clauses": [
            {
                "clause_id": "3.1",
                "parent_id": "3",
                "title": "Страховые риски",
                "text": "Страховыми рисками\nявляются ДТП, хищение, стихийные явления, действия третьих лиц, пожар.",
                "page": 4,
                "refs": [],
            },
            {
                "clause_id": "4.2.3",
                "parent_id": "4.2",
                "title": None,
                "text": "Не покрывается ущерб, если транс\u00adпортным средством управляло лицо, не указанное в договоре.",
                "page": 7,
                "refs": [],
            },
            {
                "clause_id": "4.2.4",
                "parent_id": "4.2",
                "title": None,
                "text": "Не покрывается ущерб, если водитель находился в состоянии опьянения.",
                "page": 7,
                "refs": [],
            },
            {
                "clause_id": "4.3.1",
                "parent_id": "4.3",
                "title": None,
                "text": "Не покрывается хищение, если ключи или документы были оставлены в транспортном средстве.",
                "page": 8,
                "refs": [],
            },
            {
                "clause_id": "4.3.1.1",
                "parent_id": "4.3.1",
                "title": None,
                "text": "За исключением случаев, когда ключи или документы похищены путём грабежа или разбоя.",
                "page": 8,
                "refs": [],
            },
            {
                "clause_id": "4.4.2",
                "parent_id": "4.4",
                "title": None,
                "text": "Не покрывается подтопление вследствие умышленного въезда в водоём.",
                "page": 9,
                "refs": [],
            },
            {
                "clause_id": "4.5.1",
                "parent_id": "4.5",
                "title": None,
                "text": "Не покрывается ущерб, не подтверждённый документом компетентного органа.",
                "page": 9,
                "refs": [],
            },
        ],
        "rule_drafts": {
            "3.1": {
                "rules": [{
                    "kind": "coverage",
                    "events": ["road_accident", "theft", "natural", "third_party", "fire"],
                    "when": [],
                    "unparsed_condition": "",
                    "quote": "Страховыми рисками являются ДТП, хищение, стихийные явления, действия третьих лиц, пожар.",
                }]
            },
            "4.2.3": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["road_accident"],
                    "when": [{"fact": "driver_listed", "equals": False}],
                    "unparsed_condition": "",
                    # Переносы и лишние пробелы не мешают проверке дословности
                    "quote": "Не покрывается ущерб,  если транспортным\nсредством управляло лицо, не указанное в договоре.",
                }]
            },
            "4.2.4": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["road_accident"],
                    "when": [{"fact": "driver_intoxicated", "equals": True}],
                    "unparsed_condition": "",
                    # Выдуманная цитата (>= 10 символов): должна быть помечена quote_verified=False, но не выброшена
                    "quote": "Пьяный водитель за рулём полностью лишается права на страховое возмещение.",
                }]
            },
            "4.3.1": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["theft"],
                    "when": [{"fact": "keys_or_docs_left_in_car", "equals": True}],
                    "unparsed_condition": "",
                    "quote": "Не покрывается хищение, если ключи или документы были оставлены в транспортном средстве.",
                }]
            },
            "4.3.1.1": {
                "rules": [{
                    "kind": "carve_back",
                    "events": ["theft"],
                    "when": [{"fact": "keys_taken_by_robbery", "equals": True}],
                    "unparsed_condition": "",
                    "quote": "За исключением случаев, когда ключи или документы похищены путём грабежа или разбоя.",
                }]
            },
            "4.4.2": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["natural"],
                    "when": [],
                    "unparsed_condition": "умышленный въезд в водоём",
                    "quote": "Не покрывается подтопление вследствие умышленного въезда в водоём.",
                }]
            },
            "4.5.1": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["third_party"],
                    "when": [{"fact": "authority_certificate", "equals": False}],
                    "unparsed_condition": "",
                    "quote": "Не покрывается ущерб, не подтверждённый документом компетентного органа.",
                }]
            },
        },
    }

    policy_terms = {
        "insurer": "Учебный страховщик (вымышленный)",
        "synthetic": True,
        "selected_events": ["road_accident", "theft", "natural", "third_party"],
        "selected_events_clause_id": "2.1",
        "selected_events_quote": "Застрахованные риски: ДТП, хищение, стихийные явления, действия третьих лиц.",
        "sum_insured_rub": 2_000_000,
        "sum_is_aggregate": False,
        "deductibles": [
            {
                "kind": "unconditional",
                "amount_rub": 15_000,
                "events": ["road_accident"],
                "clause_id": "2.4",
                "quote": "Безусловная франшиза по риску ДТП: 15 000 рублей.",
            },
            {
                "kind": "conditional",
                "amount_rub": 30_000,
                "events": ["third_party"],
                "clause_id": "2.5",
                "quote": "Условная франшиза по риску действий третьих лиц: 30 000 рублей.",
            },
        ],
    }
    return [policy_doc, rules_doc], policy_terms


def test_mock_example_passes_schema_quotes_carve_back_and_engine():
    """Учебный пример проходит schema.py, выдуманная цитата помечена, оговорка привязана, движок ок."""
    docs, terms = _make_mock_documents()
    res = assemble.assemble(docs, policy_terms=terms)
    assert res["unresolved"] == []

    model = PolicyModel.model_validate_json(res["policy"].model_dump_json())
    by_clause = {r.source.clause_id: r for r in model.rules}

    assert by_clause["4.2.3"].quote_verified is True
    assert by_clause["4.2.4"].quote_verified is False  # выдуманная цитата помечена, но не выброшена
    assert by_clause["4.3.1.1"].kind == "carve_back"
    assert by_clause["4.3.1.1"].cancels == by_clause["4.3.1"].rule_id

    for case in CASES:
        got = engine.evaluate(model, case["event"], case["facts"], case["loss_rub"])
        expected = dict(case["expected"])
        if expected["caveat_rules"] == ["ex_water"]:
            expected["caveat_rules"] = [by_clause["4.4.2"].rule_id]
        assert {k: got[k] for k in expected} == expected, case["name"]


def test_clause_id_and_page_taken_from_parser_not_llm():
    """Номер пункта и страница всегда берутся от №1, даже если нейросеть прислала другие."""
    docs = [{
        "doc_id": "rules_1",
        "doc_role": "rules",
        "clauses": [{
            "clause_id": "5.1",
            "parent_id": "5",
            "text": "Не покрывается езда без водительского удостоверения.",
            "page": 12,
            "refs": [],
        }],
        "rule_drafts": {
            "5.1": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["road_accident"],
                    "when": [{"fact": "driver_has_license", "equals": False}],
                    "unparsed_condition": "",
                    "clause_id": "99.9",
                    "page": 999,
                    "quote": "Не покрывается езда без водительского удостоверения.",
                }]
            }
        },
    }]

    res = assemble.assemble(docs)
    assert res["unresolved"] == []
    rule = res["policy"].rules[0]
    assert rule.source.clause_id == "5.1"
    assert rule.source.page == 12
    assert rule.source.doc_id == "rules_1"


def test_carve_back_same_clause_regardless_of_order():
    """Оговорка из того же пункта привязывается, даже если в черновике идёт первой."""
    text = (
        "4.2.3. Не является страховым случаем повреждение ТС, если им управляло лицо, "
        "не указанное в договоре, за исключением случаев эвакуации ТС."
    )
    docs = [{
        "doc_id": "rules_1",
        "doc_role": "rules",
        "clauses": [{"clause_id": "4.2.3", "parent_id": "4.2", "text": text, "page": 7, "refs": []}],
        "rule_drafts": {
            "4.2.3": {
                "rules": [
                    {
                        "kind": "carve_back",
                        "events": ["road_accident"],
                        "when": [],
                        "unparsed_condition": "эвакуация транспортного средства",
                        "quote": "за исключением случаев эвакуации ТС.",
                    },
                    {
                        "kind": "exclusion",
                        "events": ["road_accident"],
                        "when": [{"fact": "driver_listed", "equals": False}],
                        "unparsed_condition": "",
                        "quote": "если им управляло лицо, не указанное в договоре",
                    },
                ]
            }
        },
    }]

    res = assemble.assemble(docs)
    assert res["unresolved"] == []
    cb = next(r for r in res["policy"].rules if r.kind == "carve_back")
    ex = next(r for r in res["policy"].rules if r.kind == "exclusion")
    assert cb.cancels == ex.rule_id


def test_carve_back_missing_or_ambiguous_goes_to_unresolved():
    """Если запрет не найден или их несколько в пункте — не угадываем, пишем в unresolved."""
    docs = [{
        "doc_id": "rules_1",
        "doc_role": "rules",
        "clauses": [
            {
                "clause_id": "4.1",
                "parent_id": "4",
                "text": "Запрет 1 про опьянение. Запрет 2 про такси.",
                "page": 5,
                "refs": [],
            },
            {
                "clause_id": "4.1.1",
                "parent_id": "4.1",
                "text": "За исключением согласованных с полицией случаев.",
                "page": 5,
                "refs": [],
            },
            {
                "clause_id": "4.9",
                "parent_id": "4",
                "text": "За исключением обстоятельств непреодолимой силы.",
                "page": 6,
                "refs": [],
            },
        ],
        "rule_drafts": {
            "4.1": {
                "rules": [
                    {
                        "kind": "exclusion",
                        "events": ["road_accident"],
                        "when": [{"fact": "driver_intoxicated", "equals": True}],
                        "unparsed_condition": "",
                        "quote": "Запрет 1 про опьянение.",
                    },
                    {
                        "kind": "exclusion",
                        "events": ["road_accident"],
                        "when": [{"fact": "used_as_taxi", "equals": True}],
                        "unparsed_condition": "",
                        "quote": "Запрет 2 про такси.",
                    },
                ]
            },
            "4.1.1": {
                "rules": [{
                    "kind": "carve_back",
                    "events": ["road_accident"],
                    "when": [],
                    "unparsed_condition": "согласовано с полицией",
                    "quote": "За исключением согласованных с полицией случаев.",
                }]
            },
            "4.9": {
                "rules": [{
                    "kind": "carve_back",
                    "events": ["natural"],
                    "when": [],
                    "unparsed_condition": "непреодолимая сила",
                    "quote": "За исключением обстоятельств непреодолимой силы.",
                }]
            },
        },
    }]

    res = assemble.assemble(docs)
    assert all(r.kind != "carve_back" for r in res["policy"].rules)
    reasons = {item["clause_id"]: item["reason"] for item in res["unresolved"]}
    assert reasons["4.1.1"] == "ambiguous_carve_back_target"
    assert reasons["4.9"] == "carve_back_target_not_found"


def test_overrides_only_by_explicit_ref_and_rest_to_unresolved():
    """Пункт полиса заменяет пункт правил только по явной ссылке; неясное идёт в unresolved."""
    docs, terms = _make_mock_documents()
    policy_doc, rules_doc = docs

    # Явная ссылка на 4.2.3 -> заменяет ex_driver
    policy_doc["clauses"].append({
        "clause_id": "2.9",
        "parent_id": "2",
        "text": "В изменение п. 4.2.3 Правил допускается любой водитель с ВУ.",
        "page": 2,
        "refs": ["4.2.3"],
    })
    policy_doc["rule_drafts"]["2.9"] = {
        "rules": [{
            "kind": "exclusion",
            "events": ["road_accident"],
            "when": [{"fact": "driver_has_license", "equals": False}],
            "unparsed_condition": "",
            "quote": "В изменение п. 4.2.3 Правил допускается любой водитель с ВУ.",
        }]
    }

    # Ссылка на несуществующий пункт правил 9.9.9 -> в unresolved, overrides=None
    policy_doc["clauses"].append({
        "clause_id": "2.10",
        "parent_id": "2",
        "text": "В изменение п. 9.9.9 Правил особые условия для пожара.",
        "page": 2,
        "refs": ["9.9.9"],
    })
    policy_doc["rule_drafts"]["2.10"] = {
        "rules": [{
            "kind": "coverage",
            "events": ["road_accident"],
            "when": [],
            "unparsed_condition": "",
            "quote": "В изменение п. 9.9.9 Правил особые условия для пожара.",
        }]
    }

    # Пункт правил 4.6 с двумя правилами, на который ссылается полис 2.11 -> неоднозначно, в unresolved
    rules_doc["clauses"].append({
        "clause_id": "4.6",
        "parent_id": "4",
        "text": "Запрещено использование в такси. Запрещена езда без прав.",
        "page": 10,
        "refs": [],
    })
    rules_doc["rule_drafts"]["4.6"] = {
        "rules": [
            {
                "kind": "exclusion",
                "events": ["road_accident"],
                "when": [{"fact": "used_as_taxi", "equals": True}],
                "unparsed_condition": "",
                "quote": "Запрещено использование в такси.",
            },
            {
                "kind": "exclusion",
                "events": ["road_accident"],
                "when": [{"fact": "driver_has_license", "equals": False}],
                "unparsed_condition": "",
                "quote": "Запрещена езда без прав.",
            },
        ]
    }
    policy_doc["clauses"].append({
        "clause_id": "2.11",
        "parent_id": "2",
        "text": "В изменение п. 4.6 Правил разрешено использование в такси.",
        "page": 2,
        "refs": ["4.6"],
    })
    policy_doc["rule_drafts"]["2.11"] = {
        "rules": [{
            "kind": "coverage",
            "events": ["road_accident"],
            "when": [],
            "unparsed_condition": "",
            "quote": "В изменение п. 4.6 Правил разрешено использование в такси.",
        }]
    }

    res = assemble.assemble([policy_doc, rules_doc], policy_terms=terms)
    model = res["policy"]

    r_423 = next(r for r in model.rules if r.source.clause_id == "4.2.3")
    r_29 = next(r for r in model.rules if r.source.clause_id == "2.9")
    r_210 = next(r for r in model.rules if r.source.clause_id == "2.10")
    r_211 = next(r for r in model.rules if r.source.clause_id == "2.11")

    assert r_29.overrides == r_423.rule_id
    assert r_210.overrides is None
    assert r_211.overrides is None

    unresolved_by_clause = {u["clause_id"]: u["reason"] for u in res["unresolved"]}
    assert unresolved_by_clause["2.10"] == "override_target_not_found"
    assert unresolved_by_clause["2.11"] == "ambiguous_override"

    # Проверяем, что движок учитывает замену: водитель не вписан, но с ВУ -> покрывается!
    got = engine.evaluate(
        model,
        "road_accident",
        {"driver_listed": False, "driver_intoxicated": False, "driver_has_license": True, "used_as_taxi": False},
        100_000,
    )
    assert got["verdict"] == "covered"
    assert got["payout_rub"] == 85_000


def test_empty_policy_terms_and_invalid_items():
    """Отсутствующие поля полиса остаются пустыми; невалидные черновики и цитаты < 10 символов идут в unresolved."""
    docs = [{
        "doc_id": "rules_1",
        "doc_role": "rules",
        "clauses": [{"clause_id": "3.1", "parent_id": "3", "text": "Покрывается ДТП и пожар по договору.", "page": 1, "refs": []}],
        "rule_drafts": {
            "3.1": {
                "rules": [
                    {"kind": "coverage", "events": ["road_accident"], "when": [], "unparsed_condition": "", "quote": "Покрывается ДТП и пожар по договору."},
                    {"kind": "exclusion", "events": ["road_accident"], "when": [], "unparsed_condition": "", "quote": "коротко"},
                ]
            },
            "9.9": {
                "rules": [
                    {"kind": "coverage", "events": ["fire"], "when": [], "unparsed_condition": "", "quote": "Покрывается пожар автомобиля."},
                ]
            },
        },
    }]

    res = assemble.assemble(docs)
    model = res["policy"]
    assert model.selected_events is None
    assert model.selected_events_source is None
    assert model.sum_insured_rub is None
    assert model.sum_is_aggregate is None
    assert model.deductibles == []
    assert len(model.rules) == 1

    reasons = {(u["clause_id"], u["reason"]) for u in res["unresolved"]}
    assert ("3.1", "invalid_rule_draft") in reasons
    assert ("9.9", "clause_not_found") in reasons

    got = engine.evaluate(model, "road_accident", {}, 50_000)
    assert got["verdict"] == "no_data"


def test_list_drafts_format_and_invalid_policy_terms():
    """Поддержка list-формата черновиков и изоляция невалидных параметров полиса в unresolved."""
    docs = [
        {
            "doc_id": "pol_1",
            "doc_role": "policy",
            "clauses": [
                {"clause_id": "2.1", "parent_id": "2", "text": "Застрахованы риски: ДТП и пожар.", "page": 1, "refs": []},
                {"clause_id": "2.4", "parent_id": "2", "text": "Безусловная франшиза по ДТП 10 000 руб.", "page": 1, "refs": []},
            ],
            "rule_drafts": [],
        },
        {
            "doc_id": "rul_1",
            "doc_role": "rules",
            "clauses": [
                {"clause_id": "3.1", "parent_id": "3", "text": "Покрываются ДТП и пожар.", "page": 3, "refs": []},
            ],
            "rule_drafts": [
                {
                    "clause_id": "3.1",
                    "rules": [
                        {"kind": "coverage", "events": ["road_accident", "fire"], "when": [], "unparsed_condition": "", "quote": "Покрываются ДТП и пожар."},
                    ],
                }
            ],
        },
    ]
    terms = {
        "selected_events": ["road_accident"],
        "selected_events_clause_id": "2.1",
        "selected_events_quote": "Застрахованы риски: ДТП и пожар.",
        "sum_insured_rub": -500,  # невалидная сумма -> unresolved + None
        "deductibles": [
            {"kind": "unconditional", "amount_rub": 10_000, "percent_of_sum": 5, "events": ["road_accident"], "clause_id": "2.4", "quote": "Безусловная франшиза по ДТП 10 000 руб."},
        ],
    }

    res = assemble.assemble(docs, policy_terms=terms)
    model = res["policy"]
    assert model.selected_events == ["road_accident"]
    assert model.sum_insured_rub is None
    assert model.deductibles == []
    assert len(model.rules) == 1

    reasons = {(u["kind"], u["reason"]) for u in res["unresolved"]}
    assert ("sum_insured", "invalid_sum_insured") in reasons
    assert ("deductible", "invalid_deductible") in reasons

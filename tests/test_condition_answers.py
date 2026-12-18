"""Условия правил, которые нейросеть не смогла свести к словарю обстоятельств: клиент отвечает на них сам.

Раньше такое условие оставляло ответ «зависит от обстоятельств» навсегда: вопроса про него не было,
а «сверьтесь с текстом» ничего не меняло. Теперь движок просит ответ (`missing_conditions`),
экран задаёт вопрос «Да/Нет» с цитатой условия, а ответ клиента идёт в `evaluate(confirmed=...)`.
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine  # noqa: E402
import presentation  # noqa: E402
from schema import PolicyModel  # noqa: E402

MOCK = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
DRIVER_OK = {"driver_listed": True, "driver_intoxicated": False}
COVERED_BASE = 100_000


def _model(mutate) -> PolicyModel:
    data = MOCK.model_dump(mode="json")
    mutate(data)
    return PolicyModel.model_validate(data)


def _rule(data, rule_id):
    return next(r for r in data["rules"] if r["rule_id"] == rule_id)


def _with_unparsed_coverage(data):
    _rule(data, "cov_main")["unparsed_condition"] = "Факт ДТП подтверждается документами согласно п. 6.2."


def _add_rule(data, rule):
    data["rules"].append(rule)


# ---------- движок ----------

def test_unparsed_coverage_condition_is_asked_and_yes_covers():
    model = _model(_with_unparsed_coverage)
    asked = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE)
    assert asked["verdict"] == "depends"
    assert asked["missing_facts"] == [] and asked["missing_conditions"] == ["cov_main"]

    yes = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_main": True})
    assert yes["verdict"] == "covered" and yes["payout_rub"] == 85_000
    assert yes["missing_conditions"] == [] and "cov_main" not in yes["caveat_rules"]
    assert {"check": "condition_confirmed_by_user", "rule_id": "cov_main"}.items() <= next(
        t for t in yes["trace"] if t["check"] == "condition_confirmed_by_user").items()


def test_no_to_an_unparsed_coverage_condition_means_not_covered():
    model = _model(_with_unparsed_coverage)
    no = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_main": False})
    assert no["verdict"] == "not_covered" and no["payout_rub"] is None
    assert no["missing_conditions"] == []
    assert [c["rule_id"] for c in no["citations"]] == ["cov_main"]


def test_answer_about_a_condition_does_not_replace_facts_that_are_still_missing():
    model = _model(_with_unparsed_coverage)
    got = engine.evaluate(model, "road_accident", {"driver_listed": True}, COVERED_BASE, {"cov_main": True})
    assert got["verdict"] == "depends" and got["missing_facts"] == ["driver_intoxicated"]


def test_without_answers_the_engine_behaves_as_before():
    plain = engine.evaluate(MOCK, "road_accident", DRIVER_OK, COVERED_BASE)
    same = engine.evaluate(MOCK, "road_accident", DRIVER_OK, COVERED_BASE, {})
    assert plain == same and plain["missing_conditions"] == []
    # ответ про правило, у которого нет нераспознанного условия, ничего не меняет
    ignored = engine.evaluate(MOCK, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_main": False})
    assert ignored["verdict"] == "covered"


def test_matched_coverage_does_not_ask_about_other_coverage_rules():
    def mutate(data):
        _add_rule(data, {
            "rule_id": "cov_extra", "kind": "coverage", "events": ["road_accident"],
            "unparsed_condition": "при наличии справки",
            "source": {**_rule(data, "cov_main")["source"], "clause_id": "3.2", "quote": "покрывается при наличии справки"},
        })
    got = engine.evaluate(_model(mutate), "road_accident", DRIVER_OK, COVERED_BASE)
    assert got["verdict"] == "covered" and got["missing_conditions"] == []


def test_unknown_rule_or_non_bool_answer_is_rejected_and_none_is_ignored():
    with pytest.raises(ValueError):
        engine.evaluate(MOCK, "road_accident", DRIVER_OK, COVERED_BASE, {"no_such_rule": True})
    with pytest.raises(ValueError):
        engine.evaluate(MOCK, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_main": "yes"})
    got = engine.evaluate(MOCK, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_main": None})
    assert got["verdict"] == "covered"


def _with_unparsed_carve_back(data):
    ex = _rule(data, "ex_driver")
    _add_rule(data, {
        "rule_id": "cb_evacuation", "kind": "carve_back", "events": ["road_accident"], "cancels": "ex_driver",
        "unparsed_condition": "эвакуация транспортного средства",
        "source": {**ex["source"], "clause_id": "4.2.3.1", "quote": "За исключением случаев эвакуации транспортного средства."},
    })


def test_pending_carve_back_with_unparsed_condition_is_asked_and_both_answers_resolve():
    model = _model(_with_unparsed_carve_back)
    facts = {"driver_listed": False, "driver_intoxicated": False}
    asked = engine.evaluate(model, "road_accident", facts, COVERED_BASE)
    assert asked["verdict"] == "depends" and asked["missing_conditions"] == ["cb_evacuation"]

    yes = engine.evaluate(model, "road_accident", facts, COVERED_BASE, {"cb_evacuation": True})
    assert yes["verdict"] == "covered" and yes["missing_conditions"] == []
    no = engine.evaluate(model, "road_accident", facts, COVERED_BASE, {"cb_evacuation": False})
    assert no["verdict"] == "not_covered"
    assert [c["rule_id"] for c in no["citations"]] == ["ex_driver"]


def test_exclusion_with_unparsed_condition_stays_a_caveat_but_can_be_answered():
    def mutate(data):
        _add_rule(data, {
            "rule_id": "ex_taxi_like", "kind": "exclusion", "events": ["road_accident"],
            "unparsed_condition": "автомобиль использовался в гонках",
            "source": {**_rule(data, "ex_driver")["source"], "clause_id": "4.2.9", "quote": "не покрывается использование в гонках"},
        })
    model = _model(mutate)
    caveat = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE)
    assert caveat["verdict"] == "covered" and caveat["caveat_rules"] == ["ex_taxi_like"]
    assert caveat["missing_conditions"] == []  # здесь отвечать не обязательно
    applies = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE, {"ex_taxi_like": True})
    assert applies["verdict"] == "not_covered"
    absent = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE, {"ex_taxi_like": False})
    assert absent["verdict"] == "covered" and absent["caveat_rules"] == []


def _with_pointer_and_own_rule(data):
    """Лист полиса: «ДТП п. 4.1», а пункт 4.1 с настоящим условием есть в этом же документе."""
    cov = _rule(data, "cov_main")
    cov["events"] = ["theft", "natural", "third_party", "fire"]
    base = {**cov["source"]}
    _add_rule(data, {"rule_id": "cov_pointer", "kind": "coverage", "events": ["road_accident"],
                     "unparsed_condition": "п. 4.1",
                     "source": {**base, "doc_role": "policy", "clause_id": "3", "quote": "R1 ДТП п. 4.1"}})
    _add_rule(data, {"rule_id": "cov_41", "kind": "coverage", "events": ["road_accident"],
                     "unparsed_condition": "Факт ДТП подтверждается документами согласно п. 6.2.",
                     "source": {**base, "clause_id": "4.1", "quote": "результате дорожно-транспортного происшествия"}})


def test_pointer_rule_does_not_keep_the_answer_open_when_the_pointed_clause_has_its_own_rule():
    model = _model(_with_pointer_and_own_rule)
    asked = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE)
    assert asked["verdict"] == "depends" and asked["missing_conditions"] == ["cov_41"]
    yes = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_41": True})
    assert yes["verdict"] == "covered"
    no = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE, {"cov_41": False})
    assert no["verdict"] == "not_covered"


def test_pointer_rule_stays_when_the_pointed_clause_is_not_in_the_document():
    def mutate(data):
        _with_pointer_and_own_rule(data)
        data["rules"] = [r for r in data["rules"] if r["rule_id"] != "cov_41"]
    got = engine.evaluate(_model(mutate), "road_accident", DRIVER_OK, COVERED_BASE)
    assert got["verdict"] == "depends" and got["missing_conditions"] == ["cov_pointer"]


# ---------- экран ----------

def test_split_answers_separates_facts_from_condition_answers():
    facts, confirmed = presentation.split_answers(
        {"driver_listed": True, "cond:cov_main": False, "cond:cb_evacuation": True})
    assert facts == {"driver_listed": True}
    assert confirmed == {"cov_main": False, "cb_evacuation": True}


def test_screen_asks_with_the_quote_and_shows_the_answer_as_a_chip():
    model = _model(_with_unparsed_coverage)

    def screen(raw):
        facts, confirmed = presentation.split_answers(raw)
        result = engine.evaluate(model, "road_accident", facts, COVERED_BASE, confirmed)
        return presentation.present(model, presentation.Event.ROAD_ACCIDENT, raw, COVERED_BASE, result)

    asked = screen(DRIVER_OK)
    assert asked["headline"] == "ДТП: ответьте на вопросы ниже."
    (question,) = asked["questions"]
    assert question["fact"] == "cond:cov_main"
    assert question["text"] == "Выполняется ли условие из п. 3.1: «Факт ДТП подтверждается документами согласно п. 6.2.»?"

    answered = screen({**DRIVER_OK, "cond:cov_main": True})
    assert answered["verdict"] == "covered" and answered["questions"] == []
    assert {"fact": "cond:cov_main", "text": "условие из п. 3.1 выполняется"} in answered["answered"]
    refused = screen({**DRIVER_OK, "cond:cov_main": False})
    assert refused["verdict"] == "not_covered" and refused["headline"] == "ДТП: условие покрытия не выполнено."
    assert {"fact": "cond:cov_main", "text": "условие из п. 3.1 не выполняется"} in refused["answered"]


def test_carve_back_is_asked_in_its_own_words():
    model = _model(_with_unparsed_carve_back)
    facts = {"driver_listed": False, "driver_intoxicated": False}
    result = engine.evaluate(model, "road_accident", facts, COVERED_BASE)
    shown = presentation.present(model, presentation.Event.ROAD_ACCIDENT, facts, COVERED_BASE, result)
    (question,) = shown["questions"]
    assert question["text"] == "Подходит ли ваш случай под оговорку из п. 4.2.3.1: «эвакуация транспортного средства»?"


def test_a_bare_pointer_is_never_asked_about():
    def mutate(data):
        _rule(data, "cov_main")["unparsed_condition"] = "п. 4.1"
    model = _model(mutate)
    result = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE)
    assert result["missing_conditions"] == ["cov_main"]  # движок сам про такое спросил бы,
    shown = presentation.present(model, presentation.Event.ROAD_ACCIDENT, DRIVER_OK, COVERED_BASE, result)
    assert shown["questions"] == []  # а экран знает, что это указатель, а не условие
    assert "правилах, которых в загруженном файле нет" in shown["headline"]


def test_long_condition_is_shortened_in_the_question_but_not_in_the_rule():
    long_text = "условие " * 80
    def mutate(data):
        _rule(data, "cov_main")["unparsed_condition"] = long_text
    model = _model(mutate)
    result = engine.evaluate(model, "road_accident", DRIVER_OK, COVERED_BASE)
    shown = presentation.present(model, presentation.Event.ROAD_ACCIDENT, DRIVER_OK, COVERED_BASE, result)
    assert len(shown["questions"][0]["text"]) < 330 and shown["questions"][0]["text"].count("…") == 1

"""Случаи из проверки сборки: ни один не должен молча менять ответ движка."""
import pytest

import assemble
import engine

SEL = "Застрахованы все пять рисков полиса."
COV = "Страховым риском является ДТП и угон."
EXD = "Не покрывается ущерб, если водитель не указан в договоре."
UNLISTED = {"driver_listed": False, "driver_has_license": True}


def clause(cid, text, parent=None, page=1, refs=()):
    return {"clause_id": cid, "parent_id": parent, "text": text, "page": page, "refs": list(refs)}


def draft(kind, quote, events=("road_accident",), when=(), unparsed=""):
    return {"kind": kind, "events": list(events), "when": [{"fact": f, "equals": v} for f, v in when],
            "unparsed_condition": unparsed, "quote": quote}


def policy(extra=(), drafts=None):
    return {"doc_id": "pol", "doc_role": "policy", "clauses": [clause("1", SEL), *extra], "rule_drafts": drafts or {}}


def rules(extra=(), drafts=None):
    all_drafts = {"3.1": {"rules": [draft("coverage", COV, ("road_accident", "theft"))]},
                  "4.1": {"rules": [draft("exclusion", EXD, when=[("driver_listed", False)])]}}
    all_drafts.update(drafts or {})
    return {"doc_id": "rules", "doc_role": "rules",
            "clauses": [clause("3.1", COV), clause("4.1", EXD), *extra], "rule_drafts": all_drafts}


def terms(**changes):
    result = {"insurer": "X", "synthetic": True,
              "selected_events": ["road_accident", "theft"], "selected_events_clause_id": "1",
              "selected_events_quote": SEL, "sum_insured_rub": 2_000_000}
    result.update(changes)
    return result


def run(docs, **changes):
    return assemble.assemble(docs, policy_terms=terms(**changes))


def verdict(result, event="road_accident", facts=UNLISTED):
    return engine.evaluate(result["policy"], event, facts, 100_000)


def reasons(result):
    return {item["reason"] for item in result["unresolved"]}


def test_plain_reference_is_not_a_replacement():
    text = "Дополнительно к п. 4.1 не покрывается управление без водительских прав."
    extra = policy([clause("2", text, refs=["4.1"])],
                   {"2": {"rules": [draft("exclusion", text, when=[("driver_has_license", False)])]}})
    result = run([extra, rules()])
    assert all(r.overrides is None for r in result["policy"].rules)
    assert verdict(result)["verdict"] == "not_covered"


def test_replacement_needs_the_same_kind():
    text = "В изменение п. 4.1 Правил водитель может быть любым."
    extra = policy([clause("2", text, refs=["4.1"])], {"2": {"rules": [draft("coverage", text)]}})
    result = run([extra, rules()])
    assert all(r.overrides is None for r in result["policy"].rules)


def test_carve_back_without_condition_does_not_cancel():
    text = "За исключением случаев, согласованных заранее."
    result = run([policy(), rules([clause("4.1.1", text, parent="4.1")],
                                  {"4.1.1": {"rules": [draft("carve_back", text)]}})])
    assert verdict(result)["verdict"] == "depends"
    assert "empty_condition" in reasons(result)


def test_exclusion_without_condition_does_not_block_everything():
    text = "Не покрывается ущерб от естественного износа деталей."
    result = run([policy(), rules([clause("4.9", text)], {"4.9": {"rules": [draft("exclusion", text)]}})])
    got = verdict(result, facts={"driver_listed": True})
    assert got["verdict"] == "covered" and got["caveat_rules"]
    assert "empty_condition" in reasons(result)


@pytest.mark.parametrize("payload", [{"rule": []}, {"error": "timeout"}, {}])
def test_unrecognized_answer_is_reported(payload):
    result = run([policy(), rules(drafts={"4.1": payload})])
    assert "invalid_rule_draft" in reasons(result)


def test_invented_quote_does_not_select_risks():
    result = run([policy(), rules()], selected_events=["theft"],
                 selected_events_quote="Застрахован только риск угона автомобиля.")
    assert result["policy"].selected_events is None
    assert "quote_not_verified" in reasons(result)


def test_invented_quote_does_not_add_deductible():
    bad = {"kind": "unconditional", "amount_rub": 90_000, "events": ["road_accident"],
           "clause_id": "1", "quote": "Франшиза составляет девяносто тысяч рублей."}
    result = run([policy(), rules()], deductibles=[bad])
    assert result["policy"].deductibles == []


def test_carve_back_does_not_jump_to_another_exclusion():
    taxi, keys = "Не покрывается использование машины в такси.", "Ключи в машине. За исключением разбоя."
    result = run([policy(), rules(
        [clause("5", taxi), clause("5.1", keys, parent="5")],
        {"5": {"rules": [draft("exclusion", taxi, ("theft",), [("used_as_taxi", True)])]},
         "5.1": {"rules": [draft("exclusion", "коротко", ("theft",)),
                           draft("carve_back", "За исключением разбоя.", ("theft",),
                                 [("keys_taken_by_robbery", True)])]}})])
    assert all(r.cancels is None for r in result["policy"].rules)
    assert "carve_back_target_rejected" in reasons(result)


def test_carve_back_for_other_events_is_reported():
    text = "За исключением случаев разбоя."
    result = run([policy(), rules([clause("4.1.1", text, parent="4.1")],
                                  {"4.1.1": {"rules": [draft("carve_back", text, ("theft",),
                                                             [("keys_taken_by_robbery", True)])]}})])
    assert "carve_back_events_mismatch" in reasons(result)


def test_duplicate_clause_number_is_reported():
    document = rules()
    document["clauses"].append(clause("4.1", "Приложение. Совсем другой текст пункта.", page=40))
    result = run([policy(), document])
    assert "duplicate_clause_id" in reasons(result)
    assert all(r.source.page != 40 for r in result["policy"].rules)


def test_empty_risk_list_means_not_found():
    result = run([policy(), rules()], selected_events=[])
    assert result["policy"].selected_events is None


def test_wrong_type_of_deductibles_does_not_crash():
    result = run([policy(), rules()], deductibles=5)
    assert "invalid_deductible" in reasons(result)


def test_word_about_replaced_parts_is_not_a_replacement():
    text = "Не покрывается стоимость заменяемых деталей, см. п. 4.1."
    extra = policy([clause("2", text, refs=["4.1"])], {"2": {"rules": [draft("exclusion", text, unparsed="износ")]}})
    result = run([extra, rules()])
    assert all(r.overrides is None for r in result["policy"].rules)


def deductible(**changes):
    result = {"kind": "unconditional", "amount_rub": 30_000, "events": ["road_accident"],
              "clause_id": "1", "quote": SEL}
    result.update(changes)
    return result


@pytest.mark.parametrize("bad", [{"events": ["дтп"]}, {"quote": "Франшиза составляет тридцать тысяч."}])
def test_lost_deductible_blocks_payout(bad):
    result = run([policy(), rules()], deductibles=[deductible(**bad)])
    got = verdict(result, facts={"driver_listed": True})
    assert got["verdict"] == "covered" and got["payout_rub"] is None


def test_unknown_deductibles_block_payout_but_empty_list_does_not():
    assert verdict(run([policy(), rules()]), facts={"driver_listed": True})["payout_rub"] is None
    known = run([policy(), rules()], deductibles=[])
    assert verdict(known, facts={"driver_listed": True})["payout_rub"] == 100_000
    good = run([policy(), rules()], deductibles=[deductible()])
    assert verdict(good, facts={"driver_listed": True})["payout_rub"] == 70_000

"""При сборке правил из документа берём только КАСКО: исключения других рисков и «шапки» списков пропускаем."""
import assemble

SEL = "Застрахованы все пять рисков полиса."


def clause(cid, text, parent=None):
    return {"clause_id": cid, "parent_id": parent, "title": "", "text": text, "page": 1, "refs": []}


def draft(kind, quote, events=("road_accident",), unparsed="условие"):
    return {"kind": kind, "events": list(events), "when": [], "unparsed_condition": unparsed, "quote": quote}


def build(clauses, drafts, role="rules"):
    docs = [{"doc_id": "rules", "doc_role": role, "clauses": clauses, "rule_drafts": drafts}]
    if role == "rules":
        docs.append({"doc_id": "pol", "doc_role": "policy", "clauses": [clause("1", SEL)], "rule_drafts": {}})
    terms = {"insurer": "X", "synthetic": True, "selected_events": ["road_accident"],
             "selected_events_clause_id": "1", "selected_events_quote": SEL}
    return assemble.assemble(docs, policy_terms=terms)


def rule_clauses(result):
    return sorted(r.source.clause_id for r in result["policy"].rules if r.source.doc_id == "rules")


def reasons(result):
    return sorted((s["clause_id"], s["reason"]) for s in result["skipped"])


HEADER_41 = 'По рискам "Ущерб", "Гражданская ответственность" не являются страховыми случаями события, произошедшие в результате:'
LEAF_411 = "умышленных действий Страхователя."
HEADER_47 = 'По риску "Гражданская ответственность" по договору страхования также не являются страховыми случаями:'
LEAF_471 = "по требованиям о возмещении вреда членам семьи Страхователя."
GAP_49 = "По риску «GAP» не являются страховым случаем возникновение убытков Страхователя."
GAP_RENINS = "Не является страховым случаем по риску «GAP Страхование» событие, произошедшее при утрате ТС."
GAP_TINKOFF = "В рамках риска «GAP» не подлежат возмещению расходы Выгодоприобретателя."


def test_other_risks_and_list_headers_are_skipped_but_kasko_leaf_stays():
    clauses = [
        clause("4.1", HEADER_41), clause("4.1.1", LEAF_411, "4.1"),
        clause("4.7", HEADER_47), clause("4.7.1", LEAF_471, "4.7"),
        clause("4.9", GAP_49),
    ]
    drafts = {
        "4.1": {"rules": [draft("exclusion", HEADER_41)]},
        "4.1.1": {"rules": [draft("exclusion", LEAF_411)]},
        "4.7": {"rules": [draft("exclusion", HEADER_47)]},
        "4.7.1": {"rules": [draft("exclusion", LEAF_471)]},
        "4.9": {"rules": [draft("exclusion", GAP_49)]},
    }
    result = build(clauses, drafts)
    assert rule_clauses(result) == ["4.1.1"]
    assert reasons(result) == [
        ("4.1", "stem_header"), ("4.7", "out_of_scope_risk"), ("4.7.1", "out_of_scope_risk"), ("4.9", "out_of_scope_risk"),
    ]


def test_risk_named_in_different_phrasings_is_recognized():
    for text in (GAP_RENINS, GAP_TINKOFF):
        result = build([clause("12.5", text)], {"12.5": {"rules": [draft("exclusion", text)]}})
        assert rule_clauses(result) == [], text
        assert reasons(result) == [("12.5", "out_of_scope_risk")]


def test_children_inherit_scope_through_number_even_if_intermediate_clause_is_missing():
    # промежуточного пункта 4.9.1 в документе нет, подпункт всё равно относится к GAP
    clauses = [clause("4.9", GAP_49), clause("4.9.1.1", "наличием на момент заключения договора повреждений.", None)]
    drafts = {"4.9.1.1": {"rules": [draft("exclusion", "наличием на момент заключения договора повреждений.")]}}
    result = build(clauses, drafts)
    assert rule_clauses(result) == []
    assert reasons(result) == [("4.9.1.1", "out_of_scope_risk")]


def test_clause_naming_a_kasko_risk_next_to_others_stays():
    text = 'По рискам "Ущерб", "Хищение, угон" и "Несчастный случай" не возмещается вред, причинённый умышленно.'
    result = build([clause("4.4", text)], {"4.4": {"rules": [draft("exclusion", text)]}})
    assert rule_clauses(result) == ["4.4"]
    assert result["skipped"] == []


def test_leaf_that_names_kasko_risk_inside_other_risk_section_stays():
    leaf = 'По риску "Ущерб" не возмещается вред, причинённый умышленно.'
    clauses = [clause("4.7", HEADER_47), clause("4.7.5", leaf, "4.7")]
    result = build(clauses, {"4.7.5": {"rules": [draft("exclusion", leaf)]}})
    assert rule_clauses(result) == ["4.7.5"]


def test_header_without_extracted_children_is_kept():
    clauses = [clause("4.1", HEADER_41), clause("4.1.1", LEAF_411, "4.1")]
    result = build(clauses, {"4.1": {"rules": [draft("exclusion", HEADER_41)]}})
    assert rule_clauses(result) == ["4.1"]
    assert result["skipped"] == []


def test_header_with_carve_back_is_kept():
    carve = "за исключением случая, когда вред причинён при защите от нападения"
    header = HEADER_41 + " " + carve + ":"
    clauses = [clause("4.1", header), clause("4.1.1", LEAF_411, "4.1")]
    drafts = {
        "4.1": {"rules": [draft("exclusion", HEADER_41), draft("carve_back", carve)]},
        "4.1.1": {"rules": [draft("exclusion", LEAF_411)]},
    }
    result = build(clauses, drafts)
    assert rule_clauses(result) == ["4.1", "4.1", "4.1.1"]
    assert result["skipped"] == []


def test_only_exclusions_headers_are_dropped_coverage_header_stays():
    header = "Страховым случаем является ущерб, причинённый в результате:"
    clauses = [clause("3.1", header), clause("3.1.1", "ДТП с участием других транспортных средств.", "3.1")]
    drafts = {
        "3.1": {"rules": [draft("coverage", header)]},
        "3.1.1": {"rules": [draft("coverage", "ДТП с участием других транспортных средств.")]},
    }
    result = build(clauses, drafts)
    assert rule_clauses(result) == ["3.1", "3.1.1"]


def test_policy_sheet_is_not_filtered():
    text = 'Риск "Гражданская ответственность" не включён в договор.'
    result = build([clause("2", text)], {"2": {"rules": [draft("exclusion", text)]}}, role="policy")
    assert [r.source.clause_id for r in result["policy"].rules] == ["2"]
    assert result["skipped"] == []


def test_other_risk_with_the_word_damage_in_its_name_is_still_other_risk():
    text = 'По риску "Гражданская ответственность за ущерб третьим лицам" не возмещается вред, причинённый умышленно.'
    result = build([clause("4.8", text)], {"4.8": {"rules": [draft("exclusion", text)]}})
    assert rule_clauses(result) == []
    assert reasons(result) == [("4.8", "out_of_scope_risk")]


def test_parent_id_pointing_to_missing_clause_does_not_crash():
    """Приложения Ренессанса: у пункта «прил.1 2» родитель «прил.1 1» в списке пунктов отсутствует."""
    quote = "хищение ТС, если ключи оставлены в ТС"
    clauses = [
        clause("прил.1 2", "Не являются страховыми случаями: " + quote, parent="прил.1 1"),
        clause("прил.1 3", "Не является страховым случаем: повреждение шин.", parent="прил.1 1"),
        clause("4.1", HEADER_41),
        clause("4.1.1", LEAF_411, parent="нет такого"),
    ]
    drafts = {
        "прил.1 2": {"rules": [draft("exclusion", quote)]},
        "4.1.1": {"rules": [draft("exclusion", LEAF_411)]},
    }
    result = build(clauses, drafts)
    assert "прил.1 2" in rule_clauses(result)
    assert result["skipped"] == []

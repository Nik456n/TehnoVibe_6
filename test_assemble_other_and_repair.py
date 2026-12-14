"""Пункты «прочее» (other) и починка цитат при сборке модели полиса."""
import assemble
import engine

SEL = "Застрахованы все пять рисков полиса."
COV = "Страховым риском является ДТП и угон."
EXD = "Не покрывается ущерб, если водитель не указан в договоре."
OBLIGATION = "Страхователь обязан сообщить страховщику о наступлении страхового случая в течение трёх рабочих дней."
DEDUCTIBLE = "Франшиза по каждому страховому случаю составляет 30 000 рублей и вычитается из суммы выплаты."
LONG = ("Страховщик не возмещает ущерб, причинённый транспортным средством под управлением водителя "
        "в состоянии алкогольного опьянения, подтверждённого актом освидетельствования.")
UNLISTED = {"driver_listed": False, "driver_has_license": True}


def clause(cid, text, parent=None, page=1, title=""):
    return {"clause_id": cid, "parent_id": parent, "title": title, "text": text, "page": page, "refs": []}


def draft(kind, quote, events=("road_accident",), when=(), unparsed="", topic=None):
    result = {"kind": kind, "events": list(events), "when": [{"fact": f, "equals": v} for f, v in when],
              "unparsed_condition": unparsed, "quote": quote}
    if topic is not None:
        result["topic"] = topic
    return result


def build(clauses, drafts):
    rules = {"doc_id": "rules", "doc_role": "rules", "clauses": clauses, "rule_drafts": drafts}
    policy = {"doc_id": "pol", "doc_role": "policy", "clauses": [clause("1", SEL)], "rule_drafts": {}}
    terms = {"insurer": "X", "synthetic": True, "selected_events": ["road_accident", "theft"],
             "selected_events_clause_id": "1", "selected_events_quote": SEL, "sum_insured_rub": 2_000_000}
    return assemble.assemble([policy, rules], policy_terms=terms)


def only_rule(clause_text, quote, kind="exclusion"):
    result = build([clause("4.1", clause_text)],
                   {"4.1": {"rules": [draft(kind, quote, unparsed="условие")]}})
    assert len(result["policy"].rules) == 1
    return result["policy"].rules[0]


# ---------- other ----------

def test_other_goes_to_notes_not_to_rules():
    result = build([clause("7.9", OBLIGATION)],
                   {"7.9": {"rules": [draft("other", OBLIGATION, topic="obligation")]}})
    assert result["policy"].rules == []
    assert len(result["other_notes"]) == 1
    note = result["other_notes"][0]
    assert note.topic == "obligation"
    assert note.source.clause_id == "7.9"
    assert note.quote_verified and not note.quote_repaired
    assert result["unresolved"] == []


def test_other_next_to_real_rules_does_not_change_verdict():
    clauses = [clause("3.1", COV), clause("4.1", EXD), clause("7.9", OBLIGATION), clause("5.9", DEDUCTIBLE)]
    base = {"3.1": {"rules": [draft("coverage", COV, ("road_accident", "theft"))]},
            "4.1": {"rules": [draft("exclusion", EXD, when=[("driver_listed", False)])]}}
    with_other = {**base,
                  "7.9": {"rules": [draft("other", OBLIGATION, topic="obligation")]},
                  "5.9": {"rules": [draft("other", DEDUCTIBLE, topic="deductible")]}}
    plain = build(clauses, base)
    mixed = build(clauses, with_other)
    assert [r.rule_id for r in plain["policy"].rules] == [r.rule_id for r in mixed["policy"].rules]
    assert len(mixed["other_notes"]) == 2
    a = engine.evaluate(plain["policy"], "road_accident", UNLISTED, 100_000)
    b = engine.evaluate(mixed["policy"], "road_accident", UNLISTED, 100_000)
    assert a["verdict"] == b["verdict"] == "not_covered"


def test_other_topic_is_optional_and_unknown_topic_is_dropped():
    result = build([clause("8.2", OBLIGATION), clause("8.3", DEDUCTIBLE)], {
        "8.2": {"rules": [draft("other", OBLIGATION)]},
        "8.3": {"rules": [draft("other", DEDUCTIBLE, topic="что-то новое")]},
    })
    assert [n.topic for n in result["other_notes"]] == [None, None]
    assert result["unresolved"] == []


def test_other_with_empty_topic_string_means_no_topic():
    result = build([clause("8.2", OBLIGATION)], {"8.2": {"rules": [draft("other", OBLIGATION, topic="")]}})
    assert result["other_notes"][0].topic is None


def test_other_without_usable_quote_is_reported_not_lost_silently():
    result = build([clause("8.2", OBLIGATION)], {"8.2": {"rules": [draft("other", "коротко")]}})
    assert result["other_notes"] == []
    assert [item["reason"] for item in result["unresolved"]] == ["invalid_other_note"]


def test_other_notes_get_unique_ids():
    result = build([clause("8.2", OBLIGATION)], {"8.2": {"rules": [
        draft("other", OBLIGATION, topic="obligation"), draft("other", OBLIGATION, topic="obligation")]}})
    ids = [n.note_id for n in result["other_notes"]]
    assert len(ids) == 2 and len(set(ids)) == 2


def test_other_in_same_clause_does_not_break_carve_back_link():
    text = "Не покрывается ущерб при эвакуации, за исключением случаев эвакуации по решению суда."
    result = build([clause("9.1", text)], {"9.1": {"rules": [
        draft("exclusion", text, unparsed="эвакуация"),
        draft("other", text, topic="contract_condition"),
        draft("carve_back", text, unparsed="по решению суда"),
    ]}})
    kinds = sorted(r.kind for r in result["policy"].rules)
    assert kinds == ["carve_back", "exclusion"]
    assert len(result["other_notes"]) == 1


# ---------- починка цитат ----------

def test_exact_quote_is_untouched():
    rule = only_rule(EXD, EXD)
    assert rule.quote_verified and not rule.quote_repaired
    assert rule.source.quote == EXD


def test_edge_punctuation_is_stripped():
    rule = only_rule(EXD, ": «" + EXD.rstrip(".") + "»")
    assert rule.quote_verified and rule.quote_repaired
    assert rule.source.quote in EXD


def test_leading_colon_case_from_review():
    rule = only_rule(LONG, ": " + LONG)
    assert rule.quote_verified and rule.quote_repaired
    assert rule.source.quote in LONG and len(rule.source.quote) >= len(LONG) - 1


def test_near_copy_is_replaced_by_exact_fragment():
    mangled = LONG.replace("транспортным средством", "транспорт средством")  # опечатка
    rule = only_rule(LONG, mangled)
    assert rule.quote_verified and rule.quote_repaired
    assert rule.source.quote in LONG
    assert "транспортным средством" in rule.source.quote


def test_line_breaks_in_clause_do_not_matter():
    text = "Страховщик не возмещает\nущерб, причинённый\nводителем в состоянии опьянения."
    rule = only_rule(text, "Страховщик не возмещает ущерб, причинённый водителем в состоянии опьянения")
    assert rule.quote_verified


def test_paraphrase_stays_unverified():
    rule = only_rule(LONG, "Ущерб от управления пьяным водителем страховая компания не оплачивает совсем")
    assert not rule.quote_verified and not rule.quote_repaired
    assert rule.source.quote.startswith("Ущерб от управления пьяным")


def test_dropped_negation_is_not_repaired():
    flipped = LONG.replace("не возмещает", "возмещает")
    assert flipped not in LONG
    rule = only_rule(LONG, flipped)
    assert not rule.quote_verified and not rule.quote_repaired


def test_short_quote_is_not_fuzzy_matched():
    rule = only_rule(EXD, "Не покрыватся ущерб")  # 19 символов с опечаткой
    assert not rule.quote_verified and not rule.quote_repaired


def test_quote_may_come_from_title_plus_text():
    rule = only_rule_with_title()
    assert rule.quote_verified


def only_rule_with_title():
    result = build([clause("4.1", "не покрывается ущерб при угоне без ключей", title="Исключения из страхового покрытия")],
                   {"4.1": {"rules": [draft("exclusion", "Исключения из страхового покрытия не покрывается ущерб при угоне без ключей",
                                            unparsed="ключи")]}})
    return result["policy"].rules[0]


def test_repair_does_not_invent_text_in_carve_back():
    text = "Не покрывается ущерб при эвакуации, за исключением случаев эвакуации по решению суда."
    result = build([clause("9.1", text)], {"9.1": {"rules": [
        draft("exclusion", text, unparsed="эвакуация"),
        draft("carve_back", ": " + "за исключением случаев эвакуации по решению суда", unparsed="по суду"),
    ]}})
    carve = [r for r in result["policy"].rules if r.kind == "carve_back"][0]
    assert carve.quote_verified and carve.quote_repaired
    assert carve.source.quote in text


def test_find_similar_fragment_returns_none_for_unrelated_text():
    assert assemble._find_similar_fragment("совершенно другой текст про погоду и море", LONG) is None


# ---------- случаи из реальных прогонов GigaChat-3-Ultra (check-набор) ----------

def test_capital_letter_difference_is_repaired():
    text = "по настоящим Правилам не являются страховым случаем локальные повреждения салона в результате курения."
    rule = only_rule(text, "По настоящим Правилам не являются страховым случаем локальные повреждения салона в результате курения.")
    assert rule.quote_verified and rule.quote_repaired
    assert rule.source.quote in text


def test_list_number_instead_of_dash_is_repaired():
    text = "Страховщик возмещает:\n– расходы Страхователя на аренду ТС, вызванные невозможностью пользования застрахованным ТС.\n– утрату товарной стоимости (УТС)."
    rule = only_rule(text, "6. расходы Страхователя на аренду ТС, вызванные невозможностью пользования застрахованным ТС.")
    assert rule.quote_verified and rule.quote_repaired
    assert rule.source.quote.startswith("– расходы Страхователя")


def test_quote_spliced_with_ellipsis_stays_unverified():
    text = ("поломка, отказ или другое из описанных в настоящем пункте событий является следствием ДТП), "
            "в том числе вследствие попадания внутрь агрегатов посторонних предметов и веществ (гидроудар и т.п.)")
    spliced = ("поломка, отказ, выход из строя деталей, узлов и агрегатов ТС в результате его эксплуатации... "
               "в том числе вследствие попадания внутрь агрегатов посторонних предметов и веществ (гидроудар и т.п.)")
    rule = only_rule(text, spliced)
    assert not rule.quote_verified and not rule.quote_repaired

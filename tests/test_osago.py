"""Тесты ОСАГО: правила, полнота, лимиты, регресс, проверка цитат. Общий КАСКО-код не используется."""
import json
import pathlib
import subprocess
import sys

import pytest

import osago
from osago import evaluate, load_pack

ROOT = pathlib.Path(__file__).resolve().parent.parent
PACK = load_pack()


def facts(**kw):
    return dict(kw)


# ------------------------------------------------------------------ набор правил


def test_every_source_has_quote_and_page():
    sources = list(osago.iter_sources(PACK))
    assert len(sources) > 40
    for where, src in sources:
        assert len(src.quote) >= 10, where
        assert src.page, f"{where}: у цитаты нет страницы, запустите osago.py --write-pages PDF"


def test_every_decisive_rule_is_backed_by_a_quote():
    for rule in PACK.rules:
        assert rule.sources, rule.id


def test_pack_does_not_load_kasko_modules():
    code = (
        "import sys; sys.path.insert(0, %r); import osago; "
        "print(sorted(m for m in ('schema','engine','assemble','extract','pipeline','app') if m in sys.modules))"
    ) % str(ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_describe_lists_four_events_with_questions():
    info = osago.describe()
    ids = [e["id"] for e in info["events"]]
    assert ids == ["at_fault", "victim", "europrotocol", "recourse"]
    victim = next(e for e in info["events"] if e["id"] == "victim")
    assert [q["fact"] for q in victim["questions"]][0] == "only_vehicles_damaged"
    assert info["document"]["short"]


@pytest.mark.parametrize("event_id,expected", [("victim", 12), ("europrotocol", 32)])
def test_ordered_rules_cover_every_complete_set_of_answers(event_id, expected):
    count = 0
    for assignment in osago.all_fact_assignments(PACK, event_id):
        answer = evaluate(event_id, assignment)
        assert answer["verdict"] not in {"depends", "no_data"}, assignment
        assert answer["basis"], assignment
        count += 1
    assert count == expected  # 16 минус 4 набора, где у всех есть полис, а у виновного нет


def test_every_answer_has_quotes_with_pages():
    for assignment in osago.all_fact_assignments(PACK, "europrotocol"):
        for item in evaluate("europrotocol", assignment)["basis"]:
            assert item["quote"] and item["page"]


# ------------------------------------------------------------------ «я виноват»: лимиты


def test_at_fault_within_limits():
    a = evaluate("at_fault", property_loss_rub=300_000)
    assert a["verdict"] == "covered"
    assert a["payout"] == {"paid_rub": 300000, "over_rub": 0}
    assert any("400 тысяч" in b["quote"] for b in a["basis"])


def test_at_fault_over_property_limit():
    a = evaluate("at_fault", property_loss_rub=650_000)
    assert a["verdict"] == "partly"
    assert a["payout"] == {"paid_rub": 400000, "over_rub": 250000}
    prop = next(r for r in a["limits"] if r["scope"] == "property")
    assert prop["over_rub"] == 250000 and prop["paid_rub"] == 400000


def test_at_fault_health_and_property_separately():
    a = evaluate("at_fault", property_loss_rub=100_000, health_loss_rub=620_000)
    assert a["verdict"] == "partly"
    assert a["payout"] == {"paid_rub": 600000, "over_rub": 120000}
    assert {b["article"] for b in a["basis"]} == {"7"}


def test_at_fault_without_amounts_only_shows_limits():
    a = evaluate("at_fault")
    assert a["verdict"] == "no_data"
    assert [r["limit_rub"] for r in a["limits"]] == [400000, 500000]
    assert a["payout"] is None


def test_at_fault_exact_limit_is_covered():
    assert evaluate("at_fault", property_loss_rub=400_000)["verdict"] == "covered"


@pytest.mark.parametrize("bad", [-1, "100", True, float("nan"), 1e13])
def test_at_fault_rejects_bad_amounts(bad):
    with pytest.raises(ValueError):
        evaluate("at_fault", property_loss_rub=bad)


# ------------------------------------------------------------------ «виноват другой»


def test_victim_direct_settlement():
    a = evaluate("victim", facts(only_vehicles_damaged=True, collision_of_vehicles=True, all_insured=True))
    assert a["verdict"] == "covered" and a["route"] == "own_insurer"
    assert any(b["article"] == "14.1" for b in a["basis"])
    assert a["notes"], "для выплаты должны быть заметки про срок"


def test_victim_health_goes_to_culprit_insurer():
    a = evaluate("victim", facts(only_vehicles_damaged=False, culprit_insured=True))
    assert a["verdict"] == "covered" and a["route"] == "culprit_insurer"


def test_victim_health_without_culprit_policy_is_compensation():
    a = evaluate("victim", facts(only_vehicles_damaged=False, culprit_insured=False))
    assert a["route"] == "rsa" and a["verdict"] == "covered"
    assert any("имуществу" in n["text"] for n in a["notes"])


def test_victim_property_without_culprit_policy_is_not_covered():
    a = evaluate("victim", facts(only_vehicles_damaged=True, culprit_insured=False))
    assert a["verdict"] == "not_covered" and a["route"] == "culprit"
    quotes = " ".join(b["quote"] for b in a["basis"])
    assert "банкротом" in quotes and "лицензии" in quotes
    assert a["check_yourself"]


def test_victim_not_all_insured_goes_to_culprit_insurer():
    a = evaluate("victim", facts(only_vehicles_damaged=True, collision_of_vehicles=True, all_insured=False, culprit_insured=True))
    assert a["route"] == "culprit_insurer"


def test_victim_no_policy_of_culprit_means_not_everyone_insured():
    a = evaluate("victim", facts(only_vehicles_damaged=True, culprit_insured=False))
    assert a["verdict"] == "not_covered"
    assert {x["fact"] for x in a["answered"]} == {"only_vehicles_damaged", "culprit_insured", "all_insured"}


def test_victim_all_insured_implies_culprit_insured():
    a = evaluate("victim", facts(only_vehicles_damaged=True, collision_of_vehicles=True, all_insured=True, culprit_insured=True))
    assert a["route"] == "own_insurer"
    with pytest.raises(ValueError):
        evaluate("victim", facts(all_insured=True, culprit_insured=False))


def test_victim_asks_only_what_is_needed():
    a = evaluate("victim", facts(only_vehicles_damaged=True))
    assert a["verdict"] == "depends"
    asked = [q["fact"] for q in a["questions"]]
    assert set(asked) == {"collision_of_vehicles", "all_insured", "culprit_insured"}
    assert "only_vehicles_damaged" not in asked


def test_victim_decided_without_irrelevant_answers():
    # вред здоровью и у виновного есть полис: столкновение и «у всех ли полис» уже не важны
    a = evaluate("victim", facts(only_vehicles_damaged=False, culprit_insured=True))
    assert a["verdict"] == "covered" and not a["questions"]


def test_victim_no_answers_asks_everything():
    a = evaluate("victim")
    assert a["verdict"] == "depends"
    assert [q["fact"] for q in a["questions"]][0] == "only_vehicles_damaged"


# ------------------------------------------------------------------ без полиции


def test_europrotocol_400k_with_system_and_no_dispute():
    a = evaluate("europrotocol", facts(only_vehicles_damaged=True, exactly_two_vehicles=True, all_insured=True,
                                       no_disagreement=True, data_sent_via_system=True))
    assert a["verdict"] == "covered" and a["limit_rub"] == 400000
    assert len(a["notes"]) == 2


def test_europrotocol_200k_with_dispute_and_system():
    a = evaluate("europrotocol", facts(only_vehicles_damaged=True, exactly_two_vehicles=True, all_insured=True,
                                       no_disagreement=False, data_sent_via_system=True))
    assert a["verdict"] == "covered" and a["limit_rub"] == 200000


def test_europrotocol_100k_without_system():
    a = evaluate("europrotocol", facts(only_vehicles_damaged=True, exactly_two_vehicles=True, all_insured=True,
                                       no_disagreement=True, data_sent_via_system=False))
    assert a["verdict"] == "covered" and a["limit_rub"] == 100000


def test_europrotocol_dispute_without_system_needs_police():
    a = evaluate("europrotocol", facts(only_vehicles_damaged=True, exactly_two_vehicles=True, all_insured=True,
                                       no_disagreement=False, data_sent_via_system=False))
    assert a["verdict"] == "not_covered"


def test_europrotocol_injured_people_need_police_even_with_unknown_rest():
    a = evaluate("europrotocol", facts(only_vehicles_damaged=False))
    assert a["verdict"] == "not_covered" and not a["questions"]


def test_europrotocol_three_cars_need_police_without_other_answers():
    a = evaluate("europrotocol", facts(exactly_two_vehicles=False))
    assert a["verdict"] == "not_covered"


def test_europrotocol_unknown_first_asks_questions():
    a = evaluate("europrotocol", facts(only_vehicles_damaged=True))
    assert a["verdict"] == "depends" and a["questions"]


# ------------------------------------------------------------------ регресс


def test_recourse_drunk():
    a = evaluate("recourse", facts(drunk=True))
    assert a["verdict"] == "recourse"
    assert any("состоянии опьянения" in b["quote"] for b in a["basis"])
    assert not a["questions"]


def test_recourse_several_grounds_listed():
    a = evaluate("recourse", facts(drunk=True, left_scene=True), paid_rub=250_000)
    assert a["verdict"] == "recourse"
    assert len(a["details"]) == 2
    assert a["payout"] == {"recourse_up_to_rub": 250000}
    assert "250 000" in a["headline"].replace("\u00a0", " ")


def test_recourse_none_of_grounds():
    all_false = {f: False for f in PACK.event("recourse").facts}
    a = evaluate("recourse", all_false)
    assert a["verdict"] == "no_recourse"
    assert a["check_yourself"], "должна быть оговорка про основания, которые мы не проверяем"


def test_recourse_unknown_asks_only_unanswered():
    partial = {f: False for f in PACK.event("recourse").facts if f != "left_scene"}
    a = evaluate("recourse", partial)
    assert a["verdict"] == "depends"
    assert [q["fact"] for q in a["questions"]] == ["left_scene"]


def test_recourse_decided_by_one_ground_even_if_others_unknown():
    a = evaluate("recourse", facts(no_license=True))
    assert a["verdict"] == "recourse" and not a["questions"]


def test_recourse_no_answers_asks_all_grounds():
    a = evaluate("recourse")
    assert a["verdict"] == "depends"
    assert len(a["questions"]) == len(PACK.event("recourse").facts)


# ------------------------------------------------------------------ ошибки ввода


def test_unknown_event_and_fact():
    with pytest.raises(ValueError):
        evaluate("theft")
    with pytest.raises(ValueError):
        evaluate("victim", {"driver_listed": True})


def test_fact_must_be_boolean():
    with pytest.raises(ValueError):
        evaluate("recourse", {"drunk": "да"})


def test_none_fact_means_unknown():
    a = evaluate("recourse", {"drunk": None})
    assert a["verdict"] == "depends"


def test_answer_is_json_serializable():
    for event in PACK.events:
        json.dumps(evaluate(event.id), ensure_ascii=False)


# ------------------------------------------------------------------ проверка цитат по тексту закона


PAGES = [
    "Об обязательном страховании гражданской ответственности владельцев транспортных средств (с изменениями)\n"
    "Федеральный закон от 25.04.2002 N 40-ФЗ\n Страница 1\n \n"
    "Документ с изменениями и дополнениями (новая редакция)\n ИС «Кодекс: 6 поколение» Интранет\n \n"
    "Статья 7. Страховая сумма\nв части возмещения вреда,\nпричиненного имуществу каждого потерпевшего,\n400 тысяч рублей\n",
    "Об обязательном страховании гражданской ответственности владельцев транспортных средств (с изменениями)\n"
    "Федеральный закон от 25.04.2002 N 40-ФЗ\n Страница 2\n \n"
    "Документ с изменениями и дополнениями (новая редакция)\n ИС «Кодекс: 6 поколение» Интранет\n \n"
    "Статья 8. Другая статья\nтекст про 400 тысяч рублей и ничего больше\n"
    "Статья 18. Право\n1. выплата осуществляется вследствие: а) принятия решения о банкротстве;\n",
    "Об обязательном страховании гражданской ответственности владельцев транспортных средств (с изменениями)\n"
    "Федеральный закон от 25.04.2002 N 40-ФЗ\n Страница 3\n \n"
    "Документ с изменениями и дополнениями (новая редакция)\n ИС «Кодекс: 6 поколение» Интранет\n \n"
    "2. имуществу: а) принятия решения о банкротстве;\n",
]


def _body():
    return osago._build_body(PAGES)


def test_locate_quote_finds_page_and_ignores_line_breaks():
    body, starts = _body()
    page = osago.locate_quote(body, starts, "7", "причиненного имуществу каждого потерпевшего, 400 тысяч рублей")
    assert page == 1


def test_locate_quote_requires_right_article():
    body, starts = _body()
    assert osago.locate_quote(body, starts, "8", "400 тысяч рублей") == 2
    assert osago.locate_quote(body, starts, "7", "текст про 400 тысяч рублей и ничего больше") is None


def test_locate_quote_rejects_invented_text():
    body, starts = _body()
    assert osago.locate_quote(body, starts, "7", "страховая платит миллион рублей всегда") is None


def test_locate_quote_after_picks_the_right_repeat():
    body, starts = _body()
    assert osago.locate_quote(body, starts, "18", "а) принятия решения о банкротстве") == 2
    assert osago.locate_quote(body, starts, "18", "а) принятия решения о банкротстве", after="2. имуществу") == 3


@pytest.fixture(scope="module")
def law_pdf():
    path = ROOT / PACK.document.file
    if not path.exists():
        pytest.skip(f"Нет PDF закона: {path}")
    pytest.importorskip("pymupdf")
    return path


def test_all_quotes_and_pages_match_the_law_pdf(law_pdf):
    problems, found = osago.check_quotes(PACK, law_pdf)
    assert not problems, "\n".join(problems)
    assert len(found) == len(list(osago.iter_sources(PACK)))

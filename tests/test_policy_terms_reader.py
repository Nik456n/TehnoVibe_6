"""Чтение условий полиса из PDF (policy_terms_reader.py): что принимает код, а что отбрасывает.

Модель подменена: проверяем не качество нейросети, а то, что любой её ответ проходит проверку по тексту
(нет цитаты в пункте или числа в цитате, нет и утверждения) и что сбои модели не ломают разбор.
"""
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # тест можно запускать и без pytest.ini
    sys.path.insert(0, str(ROOT))

import assemble  # noqa: E402
import policy_terms_reader as reader  # noqa: E402
from schema import Event  # noqa: E402

ALL = [e.value for e in Event]
CLIENT_POLICY = ROOT / "data" / "synthetic" / "client_policy.pdf"


def _doc():
    pytest.importorskip("pymupdf")
    import pipeline

    return pipeline.document_from_pdf(CLIENT_POLICY, "client_policy", "policy")


def _risk(event, quote, clause="3"):
    return {"events": [event], "clause_id": clause, "quote": quote}


def _deductible(kind="unconditional", amount=30000, percent=0, events=None, clause="6",
                quote="безусловная франшиза 30 000 ₽"):
    return {"kind": kind, "amount_rub": amount, "percent_of_sum": percent, "events": events or ALL,
            "clause_id": clause, "quote": quote}


def _draft(**override):
    draft = {
        "risks": [
            _risk("road_accident", "R1 ДТП п. 4.1"), _risk("theft", "R2 Угон п. 4.2"),
            _risk("fire", "R3 Пожар п. 4.3"), _risk("natural", "R4 Стихийные бедствия п. 4.4"),
            _risk("third_party", "R5 Действия третьих лиц п. 4.5"),
        ],
        "sum_insured": [{"amount_rub": 2500000, "clause_id": "1", "quote": "Страховая сумма 2 500 000 ₽"}],
        "deductibles": [_deductible()],
        "deductible_absent": [],
    }
    draft.update(override)
    return reader.TermsDraft.model_validate(draft)


def _build(**override):
    return reader.build_terms(_draft(**override), _doc())


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, request):
        self.calls += 1
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=321))


def _read(client, doc=None, **kwargs):
    return reader.read_policy_terms(doc or _doc(), client, retry_delay=0, sleep_fn=lambda _: None, **kwargs)


# ---------- что отправляем в модель ----------

def test_only_relevant_clauses_are_sent():
    ids = [c["clause_id"] for c in reader.select_clauses(_doc())]
    assert ids == ["1", "3", "6"]  # сведения о договоре, риски, франшиза; не водители и не обязанности


def test_no_relevant_clauses_means_no_call():
    doc = {"doc_id": "x", "doc_role": "policy", "clauses": [
        {"clause_id": "1", "page": 1, "title": "Водители", "text": "К управлению допущен Иванов Иван."}]}
    client = FakeClient("{}")
    result = _read(client, doc)
    assert client.calls == 0 and result["terms"] == {} and result["notes"]


def test_schema_is_strict_and_lists_only_known_events():
    schema = reader.terms_schema()
    assert set(schema["required"]) == set(schema["properties"]) == {"risks", "sum_insured", "deductibles", "deductible_absent"}
    for prop in schema["properties"].values():
        item = prop["items"]
        assert set(item["required"]) == set(item["properties"])
    assert schema["properties"]["risks"]["items"]["properties"]["events"]["items"]["enum"] == ALL
    assert reader.TermsDraft.model_validate(json.loads(json.dumps(_draft().model_dump(mode="json"))))


# ---------- что принимает код ----------

def test_verified_findings_become_policy_terms_and_assemble_accepts_them():
    doc = _doc()
    result = reader.build_terms(_draft(), doc)
    terms = result["terms"]
    assert terms["selected_events"] == ALL
    assert terms["selected_events_clause_id"] == "3"
    assert terms["selected_events_quote"].startswith("R1 ДТП") and terms["selected_events_quote"].endswith("п. 4.5")
    assert terms["sum_insured_rub"] == 2_500_000
    assert result["sum_cite"]["clause_id"] == "1" and "2 500 000" in result["sum_cite"]["quote"]
    assert terms["deductibles"] == [{
        "kind": "unconditional", "amount_rub": 30000, "events": ALL, "clause_id": "6",
        "quote": "безусловная франшиза 30 000 ₽"}]
    assert result["dropped"] == [] and result["notes"] == []

    doc["policy_terms"] = terms
    model = assemble.assemble([doc], insurer="Тест", synthetic=False)["policy"]
    assert model.selected_events == list(Event)
    assert model.selected_events_source.doc_role == "policy" and model.selected_events_source.page == 1
    assert model.sum_insured_rub == 2_500_000 and model.payout_blocked is False
    assert [(d.kind, d.amount_rub) for d in model.deductibles] == [("unconditional", 30000)]


def test_made_up_quote_is_dropped():
    result = _build(risks=[_risk("road_accident", "R1 ДТП п. 4.1"), _risk("theft", "Угон входит в страховое покрытие")])
    assert result["terms"]["selected_events"] == ["road_accident"]
    assert {"what": "risk", "reason": "quote_not_found", "quote": "Угон входит в страховое покрытие"} in result["dropped"]


def test_no_risk_is_accepted_without_any_quote_from_the_text():
    result = _build(risks=[_risk("theft", "Хищение и угон застрахованы")])
    assert "selected_events" not in result["terms"]


def test_number_must_stand_in_the_quote():
    result = _build(sum_insured=[{"amount_rub": 3_000_000, "clause_id": "1", "quote": "Страховая сумма 2 500 000 ₽"}])
    assert "sum_insured_rub" not in result["terms"] and result["sum_cite"] is None
    assert result["dropped"][0]["reason"] == "number_not_in_quote"
    result = _build(deductibles=[_deductible(amount=50000)])
    assert "deductibles" not in result["terms"]
    assert any(d["reason"] == "number_not_in_quote" for d in result["dropped"])
    assert any("франшиз" in n for n in result["notes"])


def test_wrong_clause_number_is_fixed_when_quote_is_found_once():
    result = _build(sum_insured=[{"amount_rub": 2500000, "clause_id": "99", "quote": "Страховая сумма 2 500 000 ₽"}])
    assert result["terms"]["sum_insured_rub"] == 2_500_000 and result["sum_cite"]["clause_id"] == "1"


def test_short_quote_is_dropped_unless_it_can_be_widened_inside_the_named_clause():
    # пункт назван неверно: расширять нечем, и короткая цитата остаётся недостаточной
    result = _build(sum_insured=[{"amount_rub": 2500000, "clause_id": "2", "quote": "2 500 000"}])
    assert "sum_insured_rub" not in result["terms"]
    # в названном пункте то же число расширяется словами этого пункта и принимается, цифра остаётся в цитате
    result = _build(sum_insured=[{"amount_rub": 2500000, "clause_id": "1", "quote": "2 500 000"}])
    assert result["terms"]["sum_insured_rub"] == 2_500_000 and "2 500 000" in result["sum_cite"]["quote"]


def test_same_deductible_named_twice_is_one_deductible():
    twice = [_deductible(), _deductible(clause="1", quote="Безусловная, 30 000 ₽ по каждому случаю")]
    terms = _build(deductibles=twice)["terms"]
    assert len(terms["deductibles"]) == 1


def test_different_deductibles_for_same_risks_are_not_guessed():
    other = _deductible(amount=15000, clause="1", quote="Безусловная, 30 000 ₽ по каждому случаю")
    result = _build(deductibles=[_deductible(), {**other, "amount_rub": 30000, "kind": "conditional"}])
    assert "deductibles" not in result["terms"]  # неизвестно ≠ нет: выплату считать нельзя
    assert any(d["reason"] == "conflicting_deductibles" for d in result["dropped"])


def test_unknown_kind_does_not_pass_but_asks_the_client():
    result = _build(deductibles=[_deductible(kind="unknown")])
    assert "deductibles" not in result["terms"]
    assert any("условная она или безусловная" in n for n in result["notes"])


def test_one_unconfirmed_deductible_blocks_the_whole_list():
    bad = _deductible(amount=15000, events=["fire"], quote="франшиза 15 000 ₽ по пожару")
    result = _build(deductibles=[_deductible(events=["road_accident"]), bad])
    assert "deductibles" not in result["terms"]
    doc = _doc()
    doc["policy_terms"] = result["terms"]
    assert assemble.assemble([doc], insurer="Тест", synthetic=False)["policy"].payout_blocked is True


def test_percent_deductible():
    doc = _doc()
    doc["clauses"].append({"clause_id": "7", "page": 1, "title": "", "text": "Франшиза составляет 1,5 % от страховой суммы по каждому случаю."})
    draft = _draft(deductibles=[_deductible(amount=0, percent=1.5, clause="7", quote="Франшиза составляет 1,5 % от страховой суммы")])
    terms = reader.build_terms(draft, doc)["terms"]
    assert terms["deductibles"][0]["percent_of_sum"] == 1.5 and "amount_rub" not in terms["deductibles"][0]


def test_stated_absence_of_deductible_is_known_and_unstated_is_not():
    doc = {"doc_id": "p", "doc_role": "policy", "clauses": [
        {"clause_id": "1", "page": 1, "title": "Условия", "text": "Франшиза не установлена. Страховая сумма 900 000 рублей."}]}
    absent = reader.TermsDraft.model_validate({
        "risks": [], "sum_insured": [], "deductibles": [],
        "deductible_absent": [{"clause_id": "1", "quote": "Франшиза не установлена"}]})
    assert reader.build_terms(absent, doc)["terms"]["deductibles"] == []
    invented = absent.model_copy(update={"deductible_absent": [reader.AbsentDraft(clause_id="1", quote="Франшиза отсутствует полностью")]})
    assert "deductibles" not in reader.build_terms(invented, doc)["terms"]


def test_two_different_sums_are_not_guessed():
    doc = _doc()
    doc["clauses"].append({"clause_id": "8", "page": 1, "title": "", "text": "Страховая сумма по риску Хищение 1 000 000 ₽."})
    draft = _draft(sum_insured=[
        {"amount_rub": 2500000, "clause_id": "1", "quote": "Страховая сумма 2 500 000 ₽"},
        {"amount_rub": 1000000, "clause_id": "8", "quote": "Страховая сумма по риску Хищение 1 000 000 ₽"}])
    result = reader.build_terms(draft, doc)
    assert "sum_insured_rub" not in result["terms"] and result["sum_cite"] is None
    assert any("разные страховые суммы" in n for n in result["notes"])


def test_numbers_in_text():
    assert reader.numbers_in("2 500 000 ₽") == [2_500_000]
    assert reader.numbers_in("1,5 % от суммы, но не менее 20\u00a0000") == [1.5, 20_000]


# ---------- вызов модели и сбои ----------

def test_read_policy_terms_end_to_end_with_fake_model():
    client = FakeClient(_draft().model_dump_json())
    result = _read(client)
    assert client.calls == 1 and result["error"] is None and result["tokens"] == 321
    assert result["clauses_sent"] == ["1", "3", "6"]
    assert result["terms"]["sum_insured_rub"] == 2_500_000


def test_model_failures_never_raise_and_are_reported():
    for replies, attempts in (([RuntimeError("503")], 2), (["это не JSON"], 2), (['{"risks": []}'], 2)):
        client = FakeClient(*replies)
        result = _read(client)
        assert result["terms"] == {} and result["error"], replies
        assert client.calls == attempts


def test_second_try_can_succeed():
    client = FakeClient("мусор", _draft().model_dump_json())
    result = _read(client)
    assert client.calls == 2 and result["error"] is None and result["terms"]["selected_events"]


def test_without_key_there_is_no_call_and_an_error(monkeypatch):
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
    result = reader.read_policy_terms(_doc())
    assert result["terms"] == {} and "GIGACHAT_CREDENTIALS" in result["error"]


# ---------- промпт и сверка с эталоном (для того, кто настраивает промпт) ----------

def test_prompt_lives_in_a_text_file_and_covers_all_three_things():
    text = reader.PROMPT_PATH.read_text(encoding="utf-8")
    for needle in ("risks", "sum_insured", "deductibles", "deductible_absent", "Ущерб", "дословн"):
        assert needle in text
    for event in ALL:
        assert event in text


def test_prompt_path_can_be_replaced_without_touching_python(tmp_path):
    custom = tmp_path / "other_prompt.txt"
    custom.write_text("Другой промпт для проверки.", encoding="utf-8")
    seen = {}

    class Spy(FakeClient):
        def chat(self, request):
            seen["request"] = request
            return super().chat(request)

    result = _read(Spy(_draft().model_dump_json()), prompt_path=custom)
    assert result["error"] is None
    request = seen["request"]
    messages = request.messages if hasattr(request, "messages") else request["messages"]
    first = messages[0]
    content = first.content if hasattr(first, "content") else first["content"]
    assert content == "Другой промпт для проверки."


def test_compare_with_gold_separates_wrong_from_missing():
    gold = json.loads((ROOT / "data" / "synthetic" / "terms_gold.json").read_text(encoding="utf-8"))["client_policy"]
    good = _build()["terms"]
    assert set(reader.compare_with_gold(good, gold).values()) == {"верно"}

    nothing = reader.compare_with_gold({}, gold)
    assert set(nothing.values()) == {"не найдено"}

    wrong = {"selected_events": ["road_accident"], "sum_insured_rub": 2_000_000,
             "deductibles": [{"kind": "conditional", "amount_rub": 30000, "events": ALL, "clause_id": "6", "quote": "x"}]}
    verdicts = reader.compare_with_gold(wrong, gold)
    # часть рисков не нашли: это не принятое неверное, клиент отметит недостающее сам
    assert verdicts["риски"].startswith("неполно: не нашли")
    assert verdicts["сумма"].startswith("ОШИБКА") and verdicts["франшиза"].startswith("ОШИБКА")
    # а лишний риск, которого в полисе нет, это уже ошибка
    assert reader.compare_with_gold({"selected_events": ["road_accident", "fire"]}, {"events": ["road_accident"]})["риски"].startswith("ОШИБКА")

    none_gold = {"events": ALL, "sum_insured_rub": None, "deductible": "none"}
    assert reader.compare_with_gold({"deductibles": []}, none_gold)["франшиза"] == "верно"
    assert reader.compare_with_gold({"deductibles": good["deductibles"]}, none_gold)["франшиза"].startswith("ОШИБКА")


# ---------- риски названы в разных пунктах ----------

QUOTE_DTP = "Страховым риском является «Ущерб» — повреждение или гибель застрахованного транспортного средства в результате ДТП."
QUOTE_FIRE = "Страховым риском является «Пожар» — повреждение или гибель транспортного средства в результате пожара."


def _two_risk_clauses_doc():
    return {"clauses": [
        {"clause_id": "1.1", "title": "Страховые риски", "text": QUOTE_DTP, "page": 1},
        {"clause_id": "1.2", "title": "Страховые риски", "text": QUOTE_FIRE, "page": 2},
    ]}


def _risk_draft(*risks):
    return reader.TermsDraft.model_validate(
        {"risks": list(risks), "sum_insured": [], "deductibles": [], "deductible_absent": []})


def test_risks_named_in_two_clauses_are_both_kept_with_their_own_quotes():
    draft = _risk_draft(_risk("road_accident", QUOTE_DTP, "1.1"), _risk("fire", QUOTE_FIRE, "1.2"))
    result = reader.build_terms(draft, _two_risk_clauses_doc())
    # в разбор уходит один пункт: цитата набора рисков должна подтверждать все его события
    assert result["terms"]["selected_events"] == ["road_accident"]
    assert result["terms"]["selected_events_clause_id"] == "1.1"
    # а проверенное по тексту из другого пункта не выбрасывается, а отдаётся экрану подтверждения
    assert result["risks_extra"] == [{"clause_id": "1.2", "page": 2, "quote": QUOTE_FIRE, "events": ["fire"]}]
    assert result["notes"] == ["Риски названы ещё и в пункте 1.2: мы отметили их тоже, проверьте список."]
    assert result["dropped"] == []
    # для сверки с эталоном клиент видит риски из всех пунктов вместе
    assert reader.with_extra_risks(result)["selected_events"] == ["road_accident", "fire"]
    gold = {"events": ["road_accident", "fire"]}
    assert reader.compare_with_gold(reader.with_extra_risks(result), gold)["риски"] == "верно"
    assert reader.compare_with_gold(result["terms"], gold)["риски"].startswith("неполно")


def test_made_up_risk_in_another_clause_is_still_dropped():
    draft = _risk_draft(_risk("road_accident", QUOTE_DTP, "1.1"),
                        _risk("fire", "Пожар входит в страховое покрытие полностью", "1.2"))
    result = reader.build_terms(draft, _two_risk_clauses_doc())
    assert result["risks_extra"] == [] and result["notes"] == []
    assert {"what": "risk", "reason": "quote_not_found", "quote": "Пожар входит в страховое покрытие полностью"} in result["dropped"]


def test_same_risks_repeated_in_another_clause_are_not_shown_twice():
    doc = _two_risk_clauses_doc()
    doc["clauses"][1]["text"] = QUOTE_DTP + " Повторяем: это ДТП."
    draft = _risk_draft(_risk("road_accident", QUOTE_DTP, "1.1"), _risk("road_accident", QUOTE_DTP, "1.2"))
    result = reader.build_terms(draft, doc)
    assert result["risks_extra"] == [] and result["notes"] == []
    assert result["terms"]["selected_events"] == ["road_accident"]


def test_no_extra_risks_without_a_second_clause():
    result = _build()
    assert result["risks_extra"] == []
    assert reader.with_extra_risks(result) == result["terms"]


# ---------- короткие цитаты из таблицы ----------

def test_one_word_quotes_from_a_table_are_widened_with_words_of_the_same_clause():
    # живой прогон: модель процитировала в таблице рисков одно слово, цитаты короче 10 символов отбрасывались молча
    risks = [_risk("road_accident", "ДТП"), _risk("theft", "Угон"), _risk("fire", "Пожар"),
             _risk("natural", "Стихийные бедствия"), _risk("third_party", "Действия третьих лиц")]
    result = _build(risks=risks)
    terms = result["terms"]
    assert terms["selected_events"] == ALL and result["dropped"] == [] and result["notes"] == []
    assert terms["selected_events_quote"].startswith("ДТП п. 4.1") and terms["selected_events_quote"].endswith("Действия третьих лиц")
    # расширенная цитата по-прежнему дословно из пункта, а значит assemble её принимает
    doc = _doc()
    doc["policy_terms"] = terms
    model = assemble.assemble([doc], insurer="Тест", synthetic=False)["policy"]
    assert model.selected_events == list(Event)


def test_short_quote_is_not_widened_when_it_is_ambiguous_or_the_clause_is_wrong():
    doc = {"clauses": [{"clause_id": "7", "title": "Риски", "text": "Угон входит в покрытие. Угон ТС с оставленными ключами не покрывается.", "page": 1}]}
    for clause_id in ("7", "99"):
        draft = _risk_draft(_risk("theft", "Угон", clause_id))
        result = reader.build_terms(draft, doc)
        assert "selected_events" not in result["terms"], clause_id
        assert result["dropped"][0]["reason"] == "quote_not_found"
    # слова нет в пункте совсем
    assert "selected_events" not in reader.build_terms(_risk_draft(_risk("theft", "Хищение", "7")), doc)["terms"]


def test_widening_helper_only_extends_with_text_of_the_clause():
    clauses = [{"clause_id": "3", "text": "R1 ДТП п. 4.1\nR2 Угон п. 4.2"}]
    assert reader._widen_quote("ДТП", "3", clauses) == "ДТП п. 4.1"
    assert reader._widen_quote("п. 4.2", "3", clauses) == "Угон п. 4.2"      # слово в конце: расширяем влево
    assert reader._widen_quote("Достаточно длинная цитата", "3", clauses) == "Достаточно длинная цитата"
    assert reader._widen_quote("ДТ", "3", clauses) == "ДТ"                   # часть слова не расширяем


def test_short_deductible_quote_keeps_its_number_when_widened():
    result = _build(deductibles=[_deductible(quote="30 000 ₽")])
    assert result["terms"]["deductibles"][0]["amount_rub"] == 30000
    assert "30 000 ₽" in result["terms"]["deductibles"][0]["quote"]


def test_answer_of_the_model_before_checking_is_returned_for_debugging():
    raw = _draft(risks=[_risk("road_accident", "ДТП")])
    result = _read(FakeClient(raw.model_dump_json()))
    assert result["draft"]["risks"][0]["quote"] == "ДТП"                      # как ответила модель, без расширения
    assert result["terms"]["selected_events_quote"].startswith("ДТП п.")      # а в разбор ушла расширенная
    assert reader._empty("x")["draft"] is None


def test_prompt_asks_for_whole_table_rows_not_single_words():
    text = reader.PROMPT_PATH.read_text(encoding="utf-8")
    assert "не короче 10 символов" in text and "строку целиком" in text


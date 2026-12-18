"""Условия полиса, которые клиент указывает сам: риски, сумма, франшиза (user_terms.py + /policy/{id}/terms).

Без этих данных загруженный PDF даёт «нет данных» по всем событиям: список купленных рисков из PDF
не читается. Проверяем, что после ответа клиента «А если» работает на условиях из документа,
а данные клиента нигде не выдаются за цитату.
"""
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # тест можно запускать и без pytest.ini
    sys.path.insert(0, str(ROOT))

import app as server  # noqa: E402
import explain  # noqa: E402
import gaps  # noqa: E402
import policy_terms_reader as reader  # noqa: E402
import presentation  # noqa: E402
import usage_limit  # noqa: E402
from schema import Event, PolicyModel  # noqa: E402
from user_terms import DeductibleIn, UserTermsIn, apply_user_terms, is_user_source  # noqa: E402

client = TestClient(server.app)
MOCK = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
DRIVER_OK = {"driver_listed": True, "driver_intoxicated": False, "driver_has_license": True}


@pytest.fixture(autouse=True)
def _no_usage_limit(monkeypatch):
    monkeypatch.setenv("LIMIT_DISABLED", "1")
    usage_limit.reset_default_limiter()
    yield
    usage_limit.reset_default_limiter()


def _uploaded_model(monkeypatch) -> dict:
    """Загрузка PDF как у клиента: правила из документа есть, списка рисков нет."""
    pdf_bytes = (ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()

    def fake_extract(doc, **kwargs):
        doc["rule_drafts"] = {
            "4.1": {"rules": [{
                "kind": "coverage", "events": ["road_accident"], "when": [], "unparsed_condition": "",
                "quote": "в результате дорожно-транспортного происшествия",
            }]},
            "4.2": {"rules": [{
                "kind": "coverage", "events": ["theft"], "when": [], "unparsed_condition": "",
                "quote": "в результате хищения (кражи, грабежа, разбоя) при подтверждении события компетентным органом",
            }]},
            "5.2": {"rules": [{
                "kind": "exclusion", "events": ["road_accident"],
                "when": [{"fact": "driver_intoxicated", "equals": True}], "unparsed_condition": "",
                "quote": "в состоянии алкогольного, наркотического или иного токсического опьянения",
            }]},
        }
        doc["errors"] = []
        doc["aborted"] = False
        return doc

    monkeypatch.setattr(server, "extract_document", fake_extract)
    response = client.post("/analyze", files={"file": ("my_kasko.pdf", pdf_bytes, "application/pdf")})
    assert response.status_code == 200, response.text
    return response.json()


def _terms(**kwargs):
    body = {"selected_events": ["road_accident", "theft"], "sum_insured_rub": 1_000_000,
            "deductible": {"kind": "unconditional", "amount_rub": 30000}}
    body.update(kwargs)
    return body


def _scenario(policy_id, event, facts=None, loss=None):
    response = client.post("/scenario", json={"event": event, "facts": facts or {}, "loss_rub": loss,
                                              "policy_id": policy_id})
    assert response.status_code == 200, response.text
    return response.json()


# ---------- модуль user_terms ----------

def test_apply_replaces_terms_and_marks_them_as_user_data():
    updated = apply_user_terms(MOCK, UserTermsIn(
        selected_events=[Event.FIRE, Event.ROAD_ACCIDENT],
        sum_insured_rub=500_000,
        deductible=DeductibleIn(kind="conditional", percent_of_sum=2),
    ))
    assert updated.selected_events == [Event.ROAD_ACCIDENT, Event.FIRE]  # порядок как в схеме
    assert updated.sum_insured_rub == 500_000
    assert is_user_source(updated.selected_events_source)
    assert updated.selected_events_source.quote.startswith("Вы указали: ДТП, Пожар")
    [ded] = updated.deductibles
    assert (ded.kind, ded.percent_of_sum, ded.events) == ("conditional", 2, updated.selected_events)
    assert is_user_source(ded.source)
    assert updated.payout_blocked is False
    assert len(updated.rules) == len(MOCK.rules)  # правила из документа не тронуты
    # исходная модель не изменилась
    assert Event.FIRE not in MOCK.selected_events and len(MOCK.deductibles) == 2


def test_apply_twice_gives_same_result():
    terms = UserTermsIn(selected_events=[Event.THEFT], sum_insured_rub=900_000, no_deductible=True)
    once = apply_user_terms(MOCK, terms)
    assert apply_user_terms(once, terms) == once


def test_unknown_deductible_blocks_payout_and_no_deductible_does_not():
    unknown = apply_user_terms(MOCK, UserTermsIn(selected_events=[Event.THEFT]))
    assert unknown.payout_blocked is True and unknown.deductibles == []
    none = apply_user_terms(MOCK, UserTermsIn(selected_events=[Event.THEFT], no_deductible=True))
    assert none.payout_blocked is False and none.deductibles == []
    assert none.sum_insured_rub is None


@pytest.mark.parametrize("data", [
    {"selected_events": []},
    {"selected_events": ["road_accident"], "sum_insured_rub": 0},
    {"selected_events": ["road_accident"], "sum_insured_rub": -5},
    {"selected_events": ["road_accident"], "no_deductible": True, "deductible": {"amount_rub": 1000}},
    {"selected_events": ["road_accident"], "deductible": {"amount_rub": 1000, "percent_of_sum": 1}},
    {"selected_events": ["road_accident"], "deductible": {}},
    {"selected_events": ["road_accident"], "deductible": {"percent_of_sum": 150}, "sum_insured_rub": 1000},
    {"selected_events": ["road_accident"], "deductible": {"percent_of_sum": 2}},  # процент без суммы
    {"selected_events": ["flood"]},
    {"selected_events": ["road_accident"], "unknown_field": 1},
])
def test_bad_terms_are_rejected(data):
    with pytest.raises(ValidationError):
        UserTermsIn.model_validate(data)


def test_duplicate_events_are_collapsed():
    updated = apply_user_terms(MOCK, UserTermsIn(selected_events=[Event.FIRE, Event.FIRE]))
    assert updated.selected_events == [Event.FIRE]


# ---------- подписи: данные клиента не выдаются за цитату ----------

def test_user_citation_has_no_clause_or_page():
    updated = apply_user_terms(MOCK, UserTermsIn(selected_events=[Event.THEFT], sum_insured_rub=1_000_000,
                                                 deductible=DeductibleIn(amount_rub=30000)))
    cite = presentation.source_citation(updated.selected_events_source, "selected_events")
    assert cite["doc"] == "Ваши данные" and cite["by_user"] is True
    assert cite["clause_id"] == "" and cite["page"] is None
    assert cite["kind"] == "Выбранные риски"
    document_cite = presentation.source_citation(MOCK.selected_events_source, "selected_events")
    assert "by_user" not in document_cite and document_cite["doc"] == "Полис"


def test_explain_and_gaps_do_not_print_fake_clause_number():
    updated = apply_user_terms(MOCK, UserTermsIn(selected_events=[Event.THEFT], sum_insured_rub=1_000_000,
                                                 deductible=DeductibleIn(amount_rub=30000)))
    texts = []
    data = explain.explain(updated)
    texts.append(data["selected_events"]["text"])
    texts += [p["text"] for p in data["deductibles"]]
    for event_data in data["events"].values():
        texts.append(event_data["summary"])
        texts += [p["text"] for p in event_data["when_not_covered"]]
    assert all("п. user" not in t for t in texts), texts
    assert "Выбранные риски: Хищение или угон (по вашим данным)." in texts
    assert any("не выбран в полисе (по вашим данным)" in t for t in texts)
    # проверки gaps видят выбранные клиентом риски
    by_id = {i["id"]: i for i in gaps.find_gaps(updated)}
    assert by_id["risk_theft"]["status"] == "ok"
    assert by_id["risk_fire"]["status"] == "gap"


# ---------- HTTP: загрузка, затем условия полиса ----------

def test_upload_asks_for_terms_and_scenario_explains_why(monkeypatch):
    data = _uploaded_model(monkeypatch)
    assert data["needs_terms"] is True and data["terms_by_user"] is False
    assert all(e["selected"] is None for e in data["events"])
    assert data["notice"] == server.UPLOAD_NOTICE

    answer = _scenario(data["policy_id"], "road_accident", DRIVER_OK, 80_000)
    assert answer["verdict"] == "no_data"
    assert answer["needs_terms"] is True
    assert "неизвестно, входит ли этот риск в ваш полис" in answer["headline"]


def test_terms_make_scenario_work_on_uploaded_rules(monkeypatch):
    data = _uploaded_model(monkeypatch)
    pid = data["policy_id"]
    response = client.post(f"/policy/{pid}/terms", json=_terms())
    assert response.status_code == 200, response.text
    after = response.json()

    assert after["needs_terms"] is False and after["terms_by_user"] is True
    assert after["policy_id"] == pid and after["file_name"] == "my_kasko.pdf"
    assert after["notice"] == server.UPLOAD_NOTICE_WITH_TERMS
    assert after["files"]["policy_file"] == "my_kasko.pdf"
    assert {e["code"]: e["selected"] for e in after["events"]} == {
        "road_accident": True, "theft": True, "natural": False, "third_party": False, "fire": False}
    assert after["sum_insured"] == presentation.money(1_000_000)
    assert after["risks_source"]["by_user"] is True and after["risks_source"]["doc"] == "Ваши данные"
    assert after["deductibles"][0]["citation"]["by_user"] is True
    assert after["payout_blocked"] is False
    assert after["explanation"]["ready"] is True and after["gaps"]["ready"] is True

    # событие, которое клиент отметил: ответ по исключению из документа
    drunk = _scenario(pid, "road_accident", {**DRIVER_OK, "driver_intoxicated": True})
    assert drunk["verdict"] == "not_covered"
    assert any(c["doc"] == "Полис" and "опьянения" in c["quote"] for c in drunk["basis"])

    # всё в порядке: покрывается, выплата считается из суммы и франшизы клиента
    fine = _scenario(pid, "road_accident", DRIVER_OK, 80_000)
    assert fine["verdict"] == "covered"
    assert fine["payout_rub"] == 50_000
    assert presentation.money(30_000) in fine["payout_note"]
    risk_cite = next(c for c in fine["basis"] if c["kind"] == "Выбранные риски")
    assert risk_cite["by_user"] is True and risk_cite["quote"].startswith("Вы указали")

    # риск, который клиент не отметил: «не выбран», со ссылкой на его же ответ
    fire = _scenario(pid, "fire")
    assert fire["verdict"] == "not_covered"
    assert "не выбран" in fire["headline"]
    assert fire["basis"][0]["by_user"] is True


def test_terms_without_deductible_answer_do_not_compute_payout(monkeypatch):
    pid = _uploaded_model(monkeypatch)["policy_id"]
    body = {"selected_events": ["road_accident"], "sum_insured_rub": 1_000_000}
    after = client.post(f"/policy/{pid}/terms", json=body).json()
    assert after["payout_blocked"] is True
    fine = _scenario(pid, "road_accident", DRIVER_OK, 80_000)
    assert fine["verdict"] == "covered" and fine["payout_rub"] is None
    assert fine["payout_note"]

    body["no_deductible"] = True
    after = client.post(f"/policy/{pid}/terms", json=body).json()
    assert after["payout_blocked"] is False
    assert _scenario(pid, "road_accident", DRIVER_OK, 80_000)["payout_rub"] == 80_000


def test_terms_can_be_changed_again(monkeypatch):
    pid = _uploaded_model(monkeypatch)["policy_id"]
    client.post(f"/policy/{pid}/terms", json=_terms(selected_events=["road_accident"]))
    assert _scenario(pid, "theft")["verdict"] == "not_covered"
    client.post(f"/policy/{pid}/terms", json=_terms(selected_events=["theft"]))
    assert _scenario(pid, "road_accident")["verdict"] == "not_covered"
    assert "не выбран" in _scenario(pid, "road_accident")["headline"]


def test_terms_for_unknown_or_bad_request(monkeypatch):
    pid = _uploaded_model(monkeypatch)["policy_id"]
    missing = client.post("/policy/does-not-exist/terms", json=_terms())
    assert missing.status_code == 404
    assert "Загрузите PDF ещё раз" in missing.json()["detail"]
    for bad in ({"selected_events": []}, {"selected_events": ["road_accident"], "sum_insured_rub": -1}, {}):
        assert client.post(f"/policy/{pid}/terms", json=bad).status_code == 422
    # после неудачных запросов полис остался прежним
    assert _scenario(pid, "road_accident")["verdict"] == "no_data"


def test_terms_do_not_use_gigachat_or_daily_limit(monkeypatch):
    pid = _uploaded_model(monkeypatch)["policy_id"]

    def forbidden(*args, **kwargs):
        raise AssertionError("нейросеть при указании условий вызываться не должна")

    monkeypatch.setattr(server, "extract_document", forbidden)
    monkeypatch.delenv("LIMIT_DISABLED", raising=False)
    monkeypatch.setenv("LIMIT_PER_IP_PER_DAY", "1")
    monkeypatch.setenv("LIMIT_GLOBAL_PER_DAY", "1")
    usage_limit.reset_default_limiter()
    for _ in range(3):
        assert client.post(f"/policy/{pid}/terms", json=_terms()).status_code == 200


def test_demo_policy_is_not_asked_for_terms():
    data = client.get("/policy").json()
    assert data["needs_terms"] is False and data["terms_by_user"] is False
    assert data["risks_source"]["doc"] == "Полис" and "by_user" not in data["risks_source"]


def test_evicted_policy_drops_its_meta(monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOADED_POLICIES", 2)
    ids = [server._store_uploaded_policy(MOCK, {"policy_file": f"{i}.pdf"}) for i in range(3)]
    assert ids[0] not in server._UPLOADED_POLICIES and ids[0] not in server._UPLOADED_META
    assert ids[1] in server._UPLOADED_META and ids[2] in server._UPLOADED_META


# ---------- условия полиса читаются из PDF самим сайтом ----------

import json  # noqa: E402


POLICY_PDF = ROOT / "data" / "synthetic" / "client_policy.pdf"
ALL_EVENTS = [e.value for e in Event]
FOUND_IN_POLICY = {
    "risks": [
        {"events": [code], "clause_id": "3", "quote": quote} for code, quote in (
            ("road_accident", "R1 ДТП п. 4.1"), ("theft", "R2 Угон п. 4.2"), ("fire", "R3 Пожар п. 4.3"),
            ("natural", "R4 Стихийные бедствия п. 4.4"), ("third_party", "R5 Действия третьих лиц п. 4.5"))],
    "sum_insured": [{"amount_rub": 2500000, "clause_id": "1", "quote": "Страховая сумма 2 500 000 ₽"}],
    "deductibles": [{"kind": "unconditional", "amount_rub": 30000, "percent_of_sum": 0, "events": ALL_EVENTS,
                     "clause_id": "6", "quote": "безусловная франшиза 30 000 ₽"}],
    "deductible_absent": [],
}


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def chat(self, request):
        from types import SimpleNamespace
        message = SimpleNamespace(content=json.dumps(self.payload, ensure_ascii=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=10))


def _upload_policy(monkeypatch, found=FOUND_IN_POLICY, reader_fn=None):
    """Загрузка полиса: правила из пункта 3 (подмена нейросети), условия читает настоящий модуль с подменой модели."""
    def fake_extract(doc, **kwargs):
        doc["rule_drafts"] = {"3": {"rules": [{
            "kind": "coverage", "events": ["road_accident"], "when": [], "unparsed_condition": "",
            "quote": "R1 ДТП п. 4.1"}]}}
        doc["errors"] = []
        doc["aborted"] = False
        return doc

    monkeypatch.setattr(server, "extract_document", fake_extract)
    monkeypatch.setattr(server, "read_policy_terms", reader_fn or (
        lambda doc: reader.read_policy_terms(doc, _Reply(found), retry_delay=0, sleep_fn=lambda _: None)))
    response = client.post("/analyze", files={"file": ("polis.pdf", POLICY_PDF.read_bytes(), "application/pdf")})
    assert response.status_code == 200, response.text
    return response.json()


def test_terms_are_read_from_the_policy_and_work_before_any_click(monkeypatch):
    data = _upload_policy(monkeypatch)
    assert data["terms_found"] is True and data["terms_confirmed"] is False
    assert data["needs_terms"] is False and data["terms_by_user"] is False
    assert data["notice"] == server.UPLOAD_NOTICE_FOUND
    assert data["terms_prefill"] == {
        "events": ALL_EVENTS, "sum": 2_500_000, "deductible_mode": "some",
        "deductible": {"kind": "unconditional", "unit": "rub", "size": 30000}}
    cites = data["terms_cites"]
    assert cites["risks"]["doc"] == "Полис" and cites["risks"]["clause_id"] == "3" and cites["risks"]["page"] == 1
    assert cites["sum"]["clause_id"] == "1" and "2 500 000" in cites["sum"]["quote"] and cites["sum"]["kind"] == "Страховая сумма"
    assert cites["deductible"]["clause_id"] == "6"
    assert all(e["selected"] is True for e in data["events"])

    # человек ничего не вводил, а «А если» уже отвечает по условиям из полиса
    answer = _scenario(data["policy_id"], "road_accident", DRIVER_OK, 80_000)
    assert answer["verdict"] == "covered" and answer["payout_rub"] == 50_000
    risk = next(c for c in answer["basis"] if c["kind"] == "Выбранные риски")
    assert risk["doc"] == "Полис" and "by_user" not in risk


def test_confirming_found_terms_keeps_citations_from_the_policy(monkeypatch):
    data = _upload_policy(monkeypatch)
    body = {"selected_events": ALL_EVENTS, "sum_insured_rub": 2_500_000,
            "deductible": {"kind": "unconditional", "amount_rub": 30000}}
    after = client.post(f"/policy/{data['policy_id']}/terms", json=body).json()
    assert after["terms_confirmed"] is True and after["notice"] == server.UPLOAD_NOTICE_WITH_TERMS
    assert after["terms_by_user"] is False
    assert after["risks_source"]["doc"] == "Полис" and "by_user" not in after["risks_source"]
    assert after["deductibles"][0]["citation"]["doc"] == "Полис"
    assert after["terms_cites"]["sum"]["clause_id"] == "1"


def test_changed_values_are_marked_as_client_data_but_unchanged_ones_are_not(monkeypatch):
    pid = _upload_policy(monkeypatch)["policy_id"]
    body = {"selected_events": ["road_accident", "theft"], "sum_insured_rub": 2_500_000,
            "deductible": {"kind": "unconditional", "amount_rub": 30000}}
    after = client.post(f"/policy/{pid}/terms", json=body).json()
    assert after["terms_by_user"] is True and after["terms_cites"]["risks"] is None  # список рисков клиент изменил
    assert after["terms_cites"]["sum"] is not None                                    # сумму не менял
    assert after["deductibles"][0]["citation"]["doc"] == "Полис"                      # франшизу тоже

    body["sum_insured_rub"] = 3_000_000
    body["deductible"] = {"kind": "unconditional", "amount_rub": 50000}
    after = client.post(f"/policy/{pid}/terms", json=body).json()
    assert after["terms_cites"]["sum"] is None
    assert after["deductibles"][0]["citation"]["by_user"] is True


def test_partly_read_policy_asks_only_for_the_rest(monkeypatch):
    only_sum = {**FOUND_IN_POLICY, "risks": [], "deductibles": []}
    data = _upload_policy(monkeypatch, only_sum)
    assert data["terms_found"] is True and data["needs_terms"] is True
    assert data["terms_prefill"]["sum"] == 2_500_000 and data["terms_prefill"]["events"] == []
    assert data["terms_prefill"]["deductible_mode"] == "unknown"
    assert data["notice"] == server.UPLOAD_NOTICE_FOUND or data["notice"] == server.UPLOAD_NOTICE
    assert _scenario(data["policy_id"], "road_accident")["needs_terms"] is True


def test_nothing_found_or_reader_fails_leaves_the_manual_form(monkeypatch):
    def broken(doc):
        raise RuntimeError("модель недоступна")

    for kwargs in ({"found": {"risks": [], "sum_insured": [], "deductibles": [], "deductible_absent": []}},
                   {"reader_fn": broken}, {"reader_fn": lambda doc: {"terms": {}, "error": "x"}}):
        data = _upload_policy(monkeypatch, **kwargs)
        assert data["terms_found"] is False and data["needs_terms"] is True
        assert data["notice"] == server.UPLOAD_NOTICE
        assert data["terms_prefill"]["events"] == [] and data["terms_prefill"]["sum"] is None


def test_statement_that_there_is_no_deductible_counts_as_known(monkeypatch):
    found = {**FOUND_IN_POLICY, "deductibles": [],
             "deductible_absent": [{"clause_id": "6", "quote": "безусловная франшиза 30 000 ₽"}]}  # цитата реальная, смысл тестовый
    data = _upload_policy(monkeypatch, found)
    assert data["terms_prefill"]["deductible_mode"] == "none" and data["payout_blocked"] is False


def test_reader_gets_the_same_document_and_is_not_called_when_extraction_failed(monkeypatch):
    calls = []

    def spy(doc):
        calls.append(doc["doc_id"])
        return {"terms": {}}

    _upload_policy(monkeypatch, reader_fn=spy)
    assert calls == ["polis"]

    def aborted(doc, **kwargs):
        doc["rule_drafts"], doc["errors"], doc["aborted"] = {}, [{"clause_id": "3", "error": "x", "attempts": 1}], True
        return doc

    monkeypatch.setattr(server, "extract_document", aborted)
    response = client.post("/analyze", files={"file": ("polis.pdf", POLICY_PDF.read_bytes(), "application/pdf")})
    assert response.status_code == 503 and calls == ["polis"]


# ---------- риски названы в двух пунктах: второй не теряется ----------

def _read_with_extra_risks(doc):
    """Ответ чтения условий: основной пункт 3 с ДТП и проверенный отдельно пункт с угоном."""
    return {
        "terms": {"selected_events": ["road_accident"], "selected_events_clause_id": "3",
                  "selected_events_quote": "R1 ДТП п. 4.1"},
        "sum_cite": None,
        "risks_extra": [{"clause_id": "3", "page": 1, "quote": "R2 Угон п. 4.2", "events": ["theft"]}],
        "notes": ["Риски названы ещё и в пункте 3: мы отметили их тоже, проверьте список."],
        "dropped": [], "tokens": 1, "error": None, "clauses_sent": ["3"],
    }


def test_risks_from_the_second_clause_are_preticked_with_their_own_citation(monkeypatch):
    data = _upload_policy(monkeypatch, reader_fn=_read_with_extra_risks)
    assert data["terms_prefill"]["events"] == ["road_accident", "theft"]
    cites = data["terms_cites"]
    assert cites["risks"]["quote"].startswith("R1") and cites["risks"]["doc"] == "Полис"
    assert [c["quote"] for c in cites["risks_extra"]] == ["R2 Угон п. 4.2"]
    assert cites["risks_extra"][0]["kind"] == "Выбранные риски" and cites["risks_extra"][0]["page"] == 1
    assert data["terms_notes"] == ["Риски названы ещё и в пункте 3: мы отметили их тоже, проверьте список."]
    # до подтверждения в разбор идёт только то, что подтверждено одним пунктом
    assert sum(e["selected"] for e in data["events"]) == 1


def test_confirming_all_found_risks_marks_them_as_client_data_and_drops_the_extra_citation(monkeypatch):
    pid = _upload_policy(monkeypatch, reader_fn=_read_with_extra_risks)["policy_id"]
    body = {"selected_events": ["road_accident", "theft"], "no_deductible": True}
    after = client.post(f"/policy/{pid}/terms", json=body).json()
    assert after["terms_confirmed"] is True and after["terms_by_user"] is True
    assert after["terms_prefill"]["events"] == ["road_accident", "theft"]
    assert after["terms_cites"]["risks"] is None and after["terms_cites"]["risks_extra"] == []
    assert sum(e["selected"] for e in after["events"]) == 2


def test_leaving_the_extra_risks_unticked_keeps_the_citation_from_the_policy(monkeypatch):
    pid = _upload_policy(monkeypatch, reader_fn=_read_with_extra_risks)["policy_id"]
    after = client.post(f"/policy/{pid}/terms", json={"selected_events": ["road_accident"], "no_deductible": True}).json()
    assert after["terms_confirmed"] is True and after["terms_by_user"] is False
    assert after["terms_prefill"]["events"] == ["road_accident"]
    assert after["terms_cites"]["risks"]["quote"].startswith("R1") and after["terms_cites"]["risks_extra"] == []


# ---------- лист полиса отсылает к пунктам правил ----------

ALL_FIVE = ["road_accident", "theft", "fire", "natural", "third_party"]
ALL_RISKS_FOUND = {
    "risks": [{"events": [e], "clause_id": "3", "quote": q} for e, q in (
        ("road_accident", "ДТП"), ("theft", "Угон"), ("fire", "Пожар"),
        ("natural", "Стихийные бедствия"), ("third_party", "Действия третьих лиц"))],
    "sum_insured": [{"amount_rub": 2500000, "clause_id": "1", "quote": "Страховая сумма 2 500 000 ₽"}],
    "deductibles": [{"kind": "unconditional", "amount_rub": 30000, "percent_of_sum": 0, "events": ALL_FIVE,
                     "clause_id": "6", "quote": "применяется безусловная франшиза 30 000 ₽"}],
    "deductible_absent": [],
}
_TABLE_ROWS = (("road_accident", "ДТП п. 4.1", "п. 4.1"), ("theft", "Угон п. 4.2", "п. 4.2"),
               ("fire", "Пожар п. 4.3", "п. 4.3"), ("natural", "Стихийные бедствия п. 4.4", "п. 4.4"),
               ("third_party", "Действия третьих лиц п. 4.5", "п. 4.5"))


def _sheet_rules():
    """Так модель читает таблицу рисков листа полиса: «Пункт правил» превращается в нераспознанное условие."""
    return {"rules": [{"kind": "coverage", "events": [event], "when": [], "unparsed_condition": ref, "quote": quote}
                      for event, quote, ref in _TABLE_ROWS]}


def _upload(monkeypatch, pdf_path, drafts):
    def fake_extract(doc, **kwargs):
        doc["rule_drafts"] = drafts
        doc["errors"] = []
        doc["aborted"] = False
        return doc

    monkeypatch.setattr(server, "extract_document", fake_extract)
    monkeypatch.setattr(server, "read_policy_terms", lambda doc: reader.read_policy_terms(
        doc, _Reply(ALL_RISKS_FOUND), retry_delay=0, sleep_fn=lambda _: None))
    response = client.post("/analyze", files={"file": ("polis.pdf", pdf_path.read_bytes(), "application/pdf")})
    assert response.status_code == 200, response.text
    return response.json()


def test_clause_reference_is_recognised_only_when_the_condition_is_just_a_pointer():
    pointers = {"п. 4.1": "4.1", "п.4.1": "4.1", "пункт 4.1": "4.1", "см. п. 4.1": "4.1",
                "согласно п. 4.1": "4.1", "п. 4.1 правил": "4.1", "П. 12": "12"}
    for text, number in pointers.items():
        assert presentation.clause_reference(text) == number, text
    for text in ("если водитель трезв", "п. 4.1, при наличии справки", "", None):
        assert presentation.clause_reference(text) is None, text


def test_policy_sheet_alone_says_the_rules_are_missing_instead_of_asking_to_check_by_hand(monkeypatch):
    data = _upload(monkeypatch, ROOT / "data" / "synthetic" / "client_policy.pdf", {"3": _sheet_rules()})
    answer = _scenario(data["policy_id"], "road_accident", DRIVER_OK, 80_000)
    assert answer["verdict"] == "depends"
    assert "правилах, которых в загруженном файле нет" in answer["headline"]
    assert "вручную" not in answer["headline"]
    assert answer["check_yourself"] and answer["check_yourself"][0]["clause_id"] == "3"
    model = server._UPLOADED_POLICIES[data["policy_id"]]
    block = explain.explain(model)["events"]["road_accident"]
    assert "условия покрытия там описаны в п. 4.1 правил" in block["when_covered"][0]["text"]
    assert "Проверьте вручную" not in block["check_yourself"][0]["text"]
    assert "загрузите PDF вместе с правилами" in block["check_yourself"][0]["text"]


def test_policy_with_rules_in_one_pdf_answers_from_the_rules_and_does_not_ask_to_check_the_pointer(monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    import tempfile

    merged = pymupdf.open(str(ROOT / "data" / "synthetic" / "client_policy.pdf"))
    merged.insert_pdf(pymupdf.open(str(ROOT / "data" / "synthetic" / "rules.pdf")))
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "polis_s_pravilami.pdf"
        merged.save(str(path))
        drafts = {
            "3": _sheet_rules(),
            "4.1": {"rules": [{"kind": "coverage", "events": ["road_accident"], "when": [], "unparsed_condition": "",
                               "quote": "в результате дорожно-транспортного происшествия"}]},
            "4.3": {"rules": [{"kind": "coverage", "events": ["fire"], "unparsed_condition": "",
                               "when": [{"fact": "authority_certificate", "equals": True}],
                               "quote": "при подтверждении события компетентным органом"}]},
            "5.2": {"rules": [{"kind": "exclusion", "events": ALL_FIVE, "unparsed_condition": "",
                               "when": [{"fact": "driver_intoxicated", "equals": True}],
                               "quote": "управляло лицо в состоянии алкогольного, наркотического или иного токсического опьянения"}]},
        }
        data = _upload(monkeypatch, path, drafts)
    pid = data["policy_id"]
    ok = _scenario(pid, "road_accident", DRIVER_OK, 80_000)
    assert ok["verdict"] == "covered" and ok["payout_rub"] == 50_000 and ok["check_yourself"] == []
    drunk = _scenario(pid, "road_accident", {**DRIVER_OK, "driver_intoxicated": True}, 80_000)
    assert drunk["verdict"] == "not_covered"
    fire = _scenario(pid, "fire", {}, 80_000)
    assert fire["verdict"] == "depends" and fire["questions"] and fire["check_yourself"] == []
    assert "которых в загруженном файле нет" not in fire["headline"]


def test_check_yourself_wording_is_a_gentle_pointer_not_a_demand():
    sections = dict(server.SECTIONS)
    assert sections["check_yourself"] == "Если сомневаетесь, сверьте с текстом"
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "Проверьте сами" not in html and "Если сомневаетесь, сверьте с текстом" in html



# ---------- условия, которые модель не свела к словарю обстоятельств: спрашиваем клиента ----------

def _drafts_as_gigachat_read_them():
    """Черновики в том виде, как живая модель прочитала объединённый PDF (по экранам разбора).

    Пункт 4.1 получил «условие из текста» из второго предложения, пункт 4.2 тоже, а оговорка
    «за исключением грабежа или разбоя» не сведена к обстоятельству «ключи отняты силой».
    """
    def exclusion(events, when, quote, unparsed=""):
        return {"kind": "exclusion", "events": events, "when": when, "unparsed_condition": unparsed, "quote": quote}

    return {
        "3": _sheet_rules(),
        "4.1": {"rules": [{
            "kind": "coverage", "events": ["road_accident"], "when": [],
            "unparsed_condition": "Факт ДТП подтверждается документами согласно п. 6.2.",
            "quote": "Страховым случаем признаётся повреждение или гибель застрахованного транспортного средства "
                     "в результате дорожно-транспортного происшествия"}]},
        "4.2": {"rules": [{
            "kind": "coverage", "events": ["theft"], "when": [], "unparsed_condition": "документ компетентного органа",
            "quote": "при подтверждении события компетентным органом (документ компетентного органа)"}]},
        "5.2": {"rules": [exclusion(
            ALL_FIVE, [{"fact": "driver_intoxicated", "equals": True}],
            "управляло лицо в состоянии алкогольного, наркотического или иного токсического опьянения")]},
        "5.3": {"rules": [exclusion(
            ALL_FIVE, [{"fact": "driver_listed", "equals": False}],
            "не указанное в договоре страхования в качестве допущенного к управлению, "
            "если договором установлен ограниченный список водителей",
            unparsed="договором установлен ограниченный список водителей")]},
        "5.5": {"rules": [exclusion(
            ALL_FIVE, [{"fact": "driver_has_license", "equals": False}],
            "управляло лицо, не имеющее права управления транспортным средством соответствующей категории")]},
        "5.6": {"rules": [
            exclusion(["theft"], [{"fact": "keys_or_docs_left_in_car", "equals": True}],
                      "хищение транспортного средства, если ключи или документы на него были оставлены в транспортном средстве"),
            {"kind": "carve_back", "events": ["theft"], "when": [], "unparsed_condition": "за исключением грабежа или разбоя",
             "quote": "за исключением грабежа или разбоя"}]},
    }


def _upload_merged(monkeypatch, drafts):
    pymupdf = pytest.importorskip("pymupdf")
    import tempfile

    merged = pymupdf.open(str(ROOT / "data" / "synthetic" / "client_policy.pdf"))
    merged.insert_pdf(pymupdf.open(str(ROOT / "data" / "synthetic" / "rules.pdf")))
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "polis_s_pravilami.pdf"
        merged.save(str(path))
        return _upload(monkeypatch, path, drafts)


def _condition_questions(answer):
    return [q for q in answer["questions"] if q["fact"].startswith("cond:")]


def test_road_accident_with_a_condition_the_model_could_not_parse_is_asked_and_can_be_closed(monkeypatch):
    pid = _upload_merged(monkeypatch, _drafts_as_gigachat_read_them())["policy_id"]
    sober = {"driver_intoxicated": False, "driver_has_license": True}

    asked = _scenario(pid, "road_accident", sober, 80_000)
    assert asked["verdict"] == "depends" and asked["headline"] == "ДТП: ответьте на вопросы ниже."
    (question,) = asked["questions"]  # про указатель «R1 ДТП п. 4.1» из листа полиса не спрашиваем
    assert question["fact"].startswith("cond:")
    assert "Факт ДТП подтверждается документами согласно п. 6.2." in question["text"]
    assert "п. 4.1" in question["text"]

    yes = _scenario(pid, "road_accident", {**sober, question["fact"]: True}, 80_000)
    assert yes["verdict"] == "covered" and yes["payout_rub"] == 50_000
    assert yes["badge"] == "Покрывается, есть оговорка" and yes["questions"] == []
    assert [c["clause_id"] for c in yes["check_yourself"]] == ["5.3"]
    assert any(a["fact"] == question["fact"] and "выполняется" in a["text"] for a in yes["answered"])

    no = _scenario(pid, "road_accident", {**sober, question["fact"]: False}, 80_000)
    assert no["verdict"] == "not_covered" and no["headline"] == "ДТП: условие покрытия не выполнено."
    assert no["questions"] == [] and no["payout_rub"] is None


def test_theft_asks_about_the_document_and_about_the_carve_back_and_each_answer_matters(monkeypatch):
    pid = _upload_merged(monkeypatch, _drafts_as_gigachat_read_them())["policy_id"]
    left = {"keys_or_docs_left_in_car": True}

    asked = _scenario(pid, "theft", left)
    assert asked["verdict"] == "depends"
    cover_q, carve_q = _condition_questions(asked)
    assert "документ компетентного органа" in cover_q["text"] and "оговорк" in carve_q["text"]

    robbery = _scenario(pid, "theft", {**left, cover_q["fact"]: True, carve_q["fact"]: True})
    assert robbery["verdict"] == "covered"
    plain_theft = _scenario(pid, "theft", {**left, cover_q["fact"]: True, carve_q["fact"]: False})
    assert plain_theft["verdict"] == "not_covered"
    no_document = _scenario(pid, "theft", {**left, cover_q["fact"]: False})
    assert no_document["verdict"] == "not_covered" and no_document["questions"] == []


def test_condition_answers_are_checked_by_the_endpoint(monkeypatch):
    pid = _upload_merged(monkeypatch, _drafts_as_gigachat_read_them())["policy_id"]
    response = client.post("/scenario", json={"event": "road_accident", "facts": {"cond:no_such_rule": True},
                                              "policy_id": pid})
    assert response.status_code == 422


def test_example_policy_screens_do_not_change():
    answer = _scenario(None, "road_accident", DRIVER_OK, 100_000)
    assert answer["verdict"] == "covered" and answer["payout_rub"] is not None
    assert not _condition_questions(answer)

"""Сервер: ответы для экрана. Проходит и до, и после правки движка про водителя."""
import pytest
from fastapi.testclient import TestClient

import app as server
import presentation
import usage_limit
from schema import Event, Fact

client = TestClient(server.app)


@pytest.fixture(autouse=True)
def _no_usage_limit(monkeypatch):
    """По умолчанию лимит выключен, чтобы тесты не мешали друг другу; нужный тест включает его сам."""
    monkeypatch.setenv("LIMIT_DISABLED", "1")
    usage_limit.reset_default_limiter()
    yield
    usage_limit.reset_default_limiter()
DRIVER_OK = {"driver_listed": True, "driver_intoxicated": False, "driver_has_license": True}


def ask(event, facts=None, loss=None):
    response = client.post("/scenario", json={"event": event, "facts": facts or {}, "loss_rub": loss})
    assert response.status_code == 200, response.text
    return response.json()


def test_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Страховой разбор" in response.text


def test_policy_summary():
    data = client.get("/policy").json()
    assert data["synthetic"] is True
    assert [e["code"] for e in data["events"]] == [e.value for e in Event]
    assert data["sum_insured"] and data["loss_presets"][2] > 100_000
    assert data["files"]["rules_title"]
    assert data["explanation"]["groups"]


def test_every_fact_has_texts():
    assert set(presentation.QUESTIONS) == set(Fact)
    assert set(presentation.ANSWERED) == set(Fact)
    assert set(presentation.EVENT_TITLES) == set(Event)


def test_unknown_facts_become_questions():
    got = ask("road_accident")
    assert got["verdict"] == "depends"
    assert {"driver_intoxicated", "driver_listed"} <= {q["fact"] for q in got["questions"]}
    assert got["payout_note"] is None


def test_refusal_has_quote():
    got = ask("road_accident", {**DRIVER_OK, "driver_intoxicated": True}, 100_000)
    assert (got["badge"], got["tone"]) == ("Не покрывается", "bad")
    assert got["basis"] and all(c["quote"] for c in got["basis"])
    assert got["payout_text"] is None and got["condition"] is None


def test_covered_with_deductible_and_condition():
    got = ask("fire", {**DRIVER_OK, "authority_certificate": True}, 100_000)
    assert got["verdict"] == "covered"
    assert got["payout_rub"] == 70_000
    assert "франшизу" in got["payout_note"]
    assert "умышленно" in got["condition"]
    assert [q["fact"] for q in got["assumed_questions"]] == ["intentional_damage"]
    assert got["answered"]


@pytest.mark.parametrize("event, loss, part", [
    ("theft", 100_000, "угоне"),
    ("fire", 9_000_000, "превышает страховую сумму"),
])
def test_why_sum_is_not_calculated(event, loss, part):
    facts = {**DRIVER_OK, "authority_certificate": True, "keys_or_docs_left_in_car": False}
    got = ask(event, facts, loss)
    assert got["badge"] == "Покрывается, сумму не считаем"
    assert part in got["payout_note"]


def test_demo_quotes_are_found_in_documents():
    model, _ = server.load_example()
    assert model.rules and all(r.quote_verified for r in model.rules)
    assert model.selected_events_source and "R1" in model.selected_events_source.quote


def test_other_kinds_of_refusal():
    model = server.load_example()[0].model_copy(deep=True)
    model.selected_events = [Event.FIRE]
    result = server.evaluate(model, Event.THEFT, {})
    got = presentation.present(model, Event.THEFT, {}, None, result)
    assert "не выбран" in got["headline"] and got["basis"]
    facts = {"authority_certificate": False}
    result = server.evaluate(model, Event.FIRE, facts)
    got = presentation.present(model, Event.FIRE, facts, None, result)
    assert "условие покрытия" in got["headline"] and got["basis"]


def test_works_without_demo_data(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DEMO", tmp_path / "missing")
    server.load_example.cache_clear()
    try:
        assert client.get("/policy").status_code == 200
        for event in Event:
            ask(event.value, loss=100_000)
    finally:
        server.load_example.cache_clear()


def test_explanation_format(monkeypatch):
    source = {"doc_role": "rules", "clause_id": "4.1", "page": 1, "quote": "цитата из пункта"}
    phrase = {"found": True, "text": "Пожар покрыт.", "citations": [source]}
    empty = {"event": "", "summary": "", "when_covered": [], "when_not_covered": [],
             "carve_backs": [], "check_yourself": []}
    events = {e.value: {**empty, "event": e.value} for e in Event}
    events["fire"].update(
        when_covered=[phrase, {"found": True, "text": "Фраза без цитаты."},
                      {"found": False, "text": "Не нашли."}],
        check_yourself=[{**phrase, "text": "Проверьте."}])
    monkeypatch.setattr(server, "explain", lambda model: {"events": events, "deductibles": []})
    data = client.get("/policy").json()["explanation"]
    assert data["ready"] is True
    fire = next(g for g in data["groups"] if g["event"] == "fire")
    covered, check = fire["sections"]
    assert [i["text"] for i in covered["items"]] == ["Пожар покрыт.", "Не нашли."]
    assert covered["items"][0]["citations"][0]["doc"] == "Правила"
    assert check["items"][0]["citations"] == []  # цитата уже показана выше


@pytest.mark.parametrize("broken", [lambda model: 1 / 0, lambda model: ["строка"], lambda model: {}])
def test_broken_modules_do_not_break_page(monkeypatch, broken):
    monkeypatch.setattr(server, "explain", broken)
    data = client.get("/policy").json()["explanation"]
    assert data["ready"] is False and data["groups"]


def test_real_explain_is_connected():
    pytest.importorskip("explain")
    data = client.get("/policy").json()["explanation"]
    assert data["ready"] is True and len(data["groups"]) == len(Event)
    assert all(group["sections"] for group in data["groups"])
    assert data["deductible_texts"]


def test_real_gaps_are_connected():
    pytest.importorskip("gaps")
    data = client.get("/policy").json()["gaps"]
    assert data["ready"] is True
    found = [i for i in data["items"] if i["status"] == "gap"]
    assert found and all(i["citations"] for i in found)


def test_gaps_format(monkeypatch):
    source = {"doc_role": "policy", "clause_id": "6", "page": 1, "quote": "франшиза в полисе"}
    monkeypatch.setattr(server, "find_gaps", lambda model: [
        {"id": "x", "title": "Франшиза", "status": "gap", "citations": [source], "market": []}])
    data = client.get("/policy").json()["gaps"]
    assert data["items"][0]["citations"][0]["doc"] == "Полис"


def test_unknown_fact_is_rejected():
    response = client.post("/scenario", json={"event": "fire", "facts": {"moon": True}})
    assert response.status_code == 422


def test_condition_text_for_driver():
    text = presentation.condition_text(
        ["driver_has_license", "driver_intoxicated", "driver_listed", "intentional_damage"])
    assert text == ("При условии, что вы не причиняли ущерб умышленно и никому этого не поручали, "
                    "а если машиной в этот момент кто-то управлял, он был трезв, был допущен по полису "
                    "и имел права.")
    assert presentation.condition_text([]) is None


@pytest.mark.parametrize("text, event", [
    ("Машину затопило во время ливня", "natural"),
    ("У меня угнали автомобиль", "theft"),
    ("Попал в ДТП на перекрёстке", "road_accident"),
    ("Хулиганы поцарапали дверь", "third_party"),
    ("Машина сгорела ночью", "fire"),
    ("Хулиганы подожгли машину", None),
    ("Полис поможет, если что-то случится?", None),
    ("Нужна ограда у дома", None),
])
def test_question_hint(text, event):
    assert client.post("/question", json={"text": text}).json()["event"] == event


def upload(data):
    return client.post("/analyze", files={"file": ("a.pdf", data, "application/pdf")})


def pdf(text=None):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        return doc.tobytes()


def test_upload_rejects_not_pdf():
    assert upload(b"hello").status_code == 400


def test_upload_rejects_scan():
    response = upload(pdf())
    assert response.status_code == 422
    assert "Не удалось прочитать документ" in response.json()["detail"]


def test_upload_never_shows_example_as_users_policy():
    response = upload(pdf("KASKO policy"))
    assert response.status_code == 422
    assert "Не удалось прочитать документ" in response.json()["detail"]
    assert "СеверПолис" not in response.text


def test_upload_returns_readable_error_when_gigachat_unavailable(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()

    def failing_extract(doc, **kwargs):
        raise RuntimeError("Не задана переменная окружения GIGACHAT_CREDENTIALS.")

    monkeypatch.setattr(server, "extract_document", failing_extract)
    response = upload(pdf_bytes)
    assert response.status_code == 503
    assert "Не удалось прочитать документ" in response.json()["detail"]


def test_upload_returns_readable_error_when_extract_aborted(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()

    def aborted_extract(doc, **kwargs):
        doc["rule_drafts"] = {}
        doc["errors"] = [{"clause_id": "4.1", "error": "429", "attempts": 3}]
        doc["aborted"] = True
        return doc

    monkeypatch.setattr(server, "extract_document", aborted_extract)
    response = upload(pdf_bytes)
    assert response.status_code == 503
    assert "Не удалось прочитать документ" in response.json()["detail"]


def test_upload_runs_full_chain_and_evaluates_uploaded_policy(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()

    def fake_extract(doc, **kwargs):
        doc["rule_drafts"] = {
            "4.1": {
                "rules": [{
                    "kind": "coverage",
                    "events": ["road_accident"],
                    "when": [],
                    "unparsed_condition": "",
                    "quote": "в результате дорожно-транспортного происшествия",
                }]
            },
            "5.2": {
                "rules": [{
                    "kind": "exclusion",
                    "events": ["road_accident"],
                    "when": [{"fact": "driver_intoxicated", "equals": True}],
                    "unparsed_condition": "",
                    "quote": "в состоянии алкогольного, наркотического или иного токсического опьянения",
                }]
            },
        }
        doc["errors"] = []
        doc["aborted"] = False
        return doc

    monkeypatch.setattr(server, "extract_document", fake_extract)
    response = client.post("/analyze", files={"file": ("my_kasko.pdf", pdf_bytes, "application/pdf")})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ok"
    assert data["file_name"] == "my_kasko.pdf"
    assert data["synthetic"] is False
    assert data["policy_id"]
    assert data["notice"] == server.UPLOAD_NOTICE
    assert data["explanation"]["ready"] is True
    assert data["gaps"]["ready"] is True

    # Запрос /scenario по policy_id работает на загруженной модели (а не на учебном примере).
    sc = client.post(
        "/scenario",
        json={"event": "road_accident", "facts": {"driver_intoxicated": True}, "policy_id": data["policy_id"]},
    )
    assert sc.status_code == 200
    assert sc.json()["verdict"] == "no_data"  # в загруженном PDF selected_events не задан, не подменён примером



def _ok_extract(doc, **kwargs):
    doc["rule_drafts"] = {}
    doc["errors"] = []
    doc["aborted"] = False
    return doc


def test_upload_turns_off_cache_for_client_documents(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()
    seen = {}

    def spy_extract(doc, **kwargs):
        seen.update(kwargs)
        return _ok_extract(doc)

    monkeypatch.setattr(server, "extract_document", spy_extract)
    response = upload(pdf_bytes)
    assert response.status_code == 200, response.text
    assert seen.get("cache_dir", "не передан") is None


def test_upload_does_not_use_file_name_as_insurer(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()
    monkeypatch.setattr(server, "extract_document", _ok_extract)
    response = client.post("/analyze", files={"file": ("Иванов Иван полис.pdf", pdf_bytes, "application/pdf")})
    assert response.status_code == 200, response.text
    assert "Иванов" not in response.json()["insurer"]


def test_upload_rejects_document_with_too_many_clauses(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()
    monkeypatch.setattr(server, "MAX_EXTRACT_CLAUSES", 3)
    called = []
    monkeypatch.setattr(server, "extract_document", lambda doc, **kw: called.append(1) or _ok_extract(doc))
    response = upload(pdf_bytes)
    assert response.status_code == 422
    assert "слишком большой" in response.json()["detail"]
    assert not called  # до нейросети дело не дошло


def test_upload_limit_returns_429_and_rejected_files_do_not_use_it(monkeypatch):
    pdf_bytes = (server.ROOT / "data" / "synthetic" / "rules.pdf").read_bytes()
    monkeypatch.setenv("LIMIT_DISABLED", "0")
    monkeypatch.setenv("LIMIT_PER_IP_PER_DAY", "2")
    monkeypatch.setenv("LIMIT_GLOBAL_PER_DAY", "100")
    usage_limit.reset_default_limiter()
    monkeypatch.setattr(server, "extract_document", _ok_extract)

    # не PDF отклоняется до лимита и его не тратит
    assert client.post("/analyze", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code == 400

    assert upload(pdf_bytes).status_code == 200
    assert upload(pdf_bytes).status_code == 200
    third = upload(pdf_bytes)
    assert third.status_code == 429
    assert "Retry-After" in third.headers

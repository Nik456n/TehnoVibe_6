"""Тесты маршрутов ОСАГО. Страница и запросы должны работать и в основном приложении (app.py)."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

import osago_api

_app = FastAPI()
_app.include_router(osago_api.router)
mini = TestClient(_app)


def test_pack_lists_events():
    data = mini.get("/osago/pack").json()
    assert [e["id"] for e in data["events"]] == ["at_fault", "victim", "europrotocol", "recourse"]
    assert data["document"]["edition"].endswith("2025 года")


def test_scenario_returns_answer_with_quotes():
    r = mini.post("/osago/scenario", json={"event": "recourse", "facts": {"drunk": True}, "paid_rub": 120000})
    assert r.status_code == 200
    data = r.json()
    assert data["verdict"] == "recourse"
    assert data["payout"] == {"recourse_up_to_rub": 120000}
    assert data["basis"][0]["page"]


def test_scenario_limits():
    r = mini.post("/osago/scenario", json={"event": "at_fault", "property_loss_rub": 500000})
    assert r.json()["verdict"] == "partly"


def test_scenario_null_fact_means_unknown():
    r = mini.post("/osago/scenario", json={"event": "recourse", "facts": {"drunk": None}})
    assert r.status_code == 200 and r.json()["verdict"] == "depends"


def test_scenario_bad_input_is_422_not_500():
    assert mini.post("/osago/scenario", json={"event": "theft"}).status_code == 422
    assert mini.post("/osago/scenario", json={"event": "victim", "facts": {"nope": True}}).status_code == 422
    assert mini.post("/osago/scenario", json={"event": "victim", "facts": {"all_insured": True, "culprit_insured": False}}).status_code == 422
    assert mini.post("/osago/scenario", json={"event": "at_fault", "property_loss_rub": -5}).status_code == 422


def test_page_is_served():
    r = mini.get("/osago")
    assert r.status_code == 200
    assert "ОСАГО" in r.text


def test_main_app_serves_osago_and_kasko_still_works():
    import app as server

    client = TestClient(server.app)
    assert client.get("/osago").status_code == 200
    assert client.get("/osago/pack").status_code == 200
    assert client.get("/policy").status_code == 200
    assert client.get("/").status_code == 200

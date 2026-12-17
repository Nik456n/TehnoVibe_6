import json

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import usage_limit
from usage_limit import DAY_SECONDS, LimitExceeded, UsageLimiter


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def make(**kwargs):
    clock = kwargs.pop("clock", FakeClock())
    return UsageLimiter(clock=clock, **kwargs), clock


def test_third_use_from_same_ip_is_blocked():
    limiter, _ = make(per_ip=2, global_cap=100)
    limiter.consume("1.1.1.1")
    limiter.consume("1.1.1.1")
    with pytest.raises(LimitExceeded) as err:
        limiter.consume("1.1.1.1")
    assert err.value.scope == "ip"


def test_other_ip_is_not_affected():
    limiter, _ = make(per_ip=1, global_cap=100)
    limiter.consume("1.1.1.1")
    limiter.consume("2.2.2.2")
    with pytest.raises(LimitExceeded):
        limiter.consume("1.1.1.1")


def test_global_cap_blocks_everyone():
    limiter, _ = make(per_ip=5, global_cap=3)
    for ip in ("1.1.1.1", "2.2.2.2", "3.3.3.3"):
        limiter.consume(ip)
    with pytest.raises(LimitExceeded) as err:
        limiter.consume("4.4.4.4")
    assert err.value.scope == "global"


def test_blocked_attempt_does_not_use_up_the_limit():
    limiter, clock = make(per_ip=1, global_cap=100)
    limiter.consume("1.1.1.1")
    for _ in range(5):
        with pytest.raises(LimitExceeded):
            limiter.consume("1.1.1.1")
    clock.now += DAY_SECONDS + 1
    limiter.consume("1.1.1.1")


def test_window_is_rolling_and_retry_after_is_exact():
    limiter, clock = make(per_ip=1, global_cap=100)
    limiter.consume("1.1.1.1")
    clock.now += 3600
    with pytest.raises(LimitExceeded) as err:
        limiter.consume("1.1.1.1")
    assert err.value.retry_after == DAY_SECONDS - 3600
    clock.now += DAY_SECONDS - 3600 + 1
    limiter.consume("1.1.1.1")


def test_allowlisted_ip_is_unlimited():
    limiter, _ = make(per_ip=1, global_cap=1, allow_ips=["9.9.9.9"])
    for _ in range(10):
        limiter.consume("9.9.9.9")
    limiter.consume("1.1.1.1")


def test_disabled_limiter_lets_everything_through():
    limiter, _ = make(per_ip=1, global_cap=1, enabled=False)
    for _ in range(10):
        limiter.consume("1.1.1.1")


def test_state_survives_restart_and_stores_no_raw_ip(tmp_path):
    state = tmp_path / "usage.json"
    clock = FakeClock()
    first = UsageLimiter(per_ip=1, global_cap=10, state_file=state, clock=clock)
    first.consume("1.2.3.4")
    assert "1.2.3.4" not in state.read_text(encoding="utf-8")

    second = UsageLimiter(per_ip=1, global_cap=10, state_file=state, clock=clock)
    with pytest.raises(LimitExceeded):
        second.consume("1.2.3.4")


def test_broken_state_file_does_not_crash(tmp_path):
    state = tmp_path / "usage.json"
    state.write_text("{не json", encoding="utf-8")
    limiter = UsageLimiter(per_ip=1, global_cap=10, state_file=state, clock=FakeClock())
    limiter.consume("1.1.1.1")
    assert json.loads(state.read_text(encoding="utf-8"))["all"]


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        UsageLimiter(per_ip=0)


@pytest.fixture
def client(monkeypatch):
    for name in ("LIMIT_PER_IP_PER_DAY", "LIMIT_GLOBAL_PER_DAY", "LIMIT_ALLOW_IPS",
                 "LIMIT_DISABLED", "USAGE_LIMIT_FILE", "TRUST_PROXY_HEADERS",
                 "CLIENT_IP_HEADER", "LIMIT_DEBUG"):
        monkeypatch.delenv(name, raising=False)
    usage_limit.reset_default_limiter()
    app = FastAPI()

    @app.post("/expensive")
    def expensive(request: Request):
        usage_limit.guard(request)
        return {"ok": True}

    @app.get("/free")
    def free():
        return {"ok": True}

    yield TestClient(app)
    usage_limit.reset_default_limiter()


def test_endpoint_answers_429_with_retry_after_on_third_call(client):
    assert client.post("/expensive").status_code == 200
    assert client.post("/expensive").status_code == 200
    blocked = client.post("/expensive")
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    assert "2" in blocked.json()["detail"]


def test_free_endpoints_are_not_limited(client):
    for _ in range(10):
        assert client.get("/free").status_code == 200


def test_env_settings_are_applied(client, monkeypatch):
    monkeypatch.setenv("LIMIT_PER_IP_PER_DAY", "1")
    usage_limit.reset_default_limiter()
    assert client.post("/expensive").status_code == 200
    assert client.post("/expensive").status_code == 429


def test_disabled_by_env(client, monkeypatch):
    monkeypatch.setenv("LIMIT_DISABLED", "1")
    usage_limit.reset_default_limiter()
    for _ in range(5):
        assert client.post("/expensive").status_code == 200


def test_forwarded_header_ignored_by_default(client):
    for fake in ("5.5.5.1", "5.5.5.2", "5.5.5.3"):
        response = client.post("/expensive", headers={"x-forwarded-for": fake})
    assert response.status_code == 429


def test_forwarded_header_used_behind_trusted_proxy(client, monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
    usage_limit.reset_default_limiter()
    # Клиент подделал первую запись; наш прокси дописал настоящий адрес последним.
    for _ in range(2):
        assert client.post("/expensive", headers={"x-forwarded-for": "6.6.6.6, 7.7.7.7"}).status_code == 200
    assert client.post("/expensive", headers={"x-forwarded-for": "8.8.8.8, 7.7.7.7"}).status_code == 429
    assert client.post("/expensive", headers={"x-forwarded-for": "6.6.6.6, 7.7.7.8"}).status_code == 200


def test_client_ip_header_overrides_forwarded_chain(client, monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
    monkeypatch.setenv("CLIENT_IP_HEADER", "cf-connecting-ip")
    usage_limit.reset_default_limiter()
    # Последняя запись X-Forwarded-For меняется (адреса прокси), а настоящий адрес клиента один и тот же.
    for proxy in ("10.0.0.1", "10.0.0.2"):
        headers = {"x-forwarded-for": f"9.9.9.9, {proxy}", "cf-connecting-ip": "203.0.113.5"}
        assert client.post("/expensive", headers=headers).status_code == 200
    third = {"x-forwarded-for": "9.9.9.9, 10.0.0.3", "cf-connecting-ip": "203.0.113.5"}
    assert client.post("/expensive", headers=third).status_code == 429
    other = {"x-forwarded-for": "9.9.9.9, 10.0.0.3", "cf-connecting-ip": "203.0.113.6"}
    assert client.post("/expensive", headers=other).status_code == 200


def test_without_client_ip_header_in_request_falls_back_to_forwarded_chain(client, monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
    monkeypatch.setenv("CLIENT_IP_HEADER", "cf-connecting-ip")
    usage_limit.reset_default_limiter()
    for _ in range(2):
        assert client.post("/expensive", headers={"x-forwarded-for": "6.6.6.6, 7.7.7.7"}).status_code == 200
    assert client.post("/expensive", headers={"x-forwarded-for": "6.6.6.6, 7.7.7.7"}).status_code == 429


def test_debug_log_only_when_enabled(client, monkeypatch, caplog):
    headers = {"x-forwarded-for": "6.6.6.6, 7.7.7.7", "cf-connecting-ip": "203.0.113.5"}
    with caplog.at_level("WARNING", logger="usage_limit"):
        client.post("/expensive", headers=headers)
    assert "usage_limit debug" not in caplog.text

    monkeypatch.setenv("LIMIT_DEBUG", "1")
    usage_limit.reset_default_limiter()
    with caplog.at_level("WARNING", logger="usage_limit"):
        client.post("/expensive", headers=headers)
    assert "usage_limit debug" in caplog.text
    assert "203.0.113.5" in caplog.text and "6.6.6.6, 7.7.7.7" in caplog.text

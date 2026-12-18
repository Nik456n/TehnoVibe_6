"""Автотесты extract.py с поддельным клиентом (без сети)."""
import json
import pathlib
from types import SimpleNamespace

import assemble
import extract
import pipeline
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYNTH_RULES_PDF = ROOT / "data" / "synthetic" / "rules.pdf"


def _fake_response(content: str, tokens: int = 120):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(total_tokens=tokens),
    )


class FakeGigaChat:
    """Поддельный клиент, имитирующий GigaChat API без сетевых запросов."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def chat(self, request):
        self.calls.append(request)
        return self.handler(request, len(self.calls))


def _sample_doc():
    return {
        "doc_id": "demo_rules",
        "doc_role": "rules",
        "clauses": [
            {
                "clause_id": "4.1",
                "parent_id": "4",
                "title": "Страховые риски",
                "text": "ДТП. Страховым случаем признаётся повреждение ТС в результате ДТП.",
                "page": 1,
                "refs": [],
            },
            {
                "clause_id": "5.2",
                "parent_id": "5",
                "title": "Исключения",
                "text": "Не является страховым случаем событие, если водитель был в состоянии опьянения.",
                "page": 1,
                "refs": [],
            },
        ],
        "to_extract": ["4.1", "5.2"],
    }


def test_extract_caches_on_second_run_and_assembles(tmp_path, capsys):
    payloads = [
        json.dumps({
            "rules": [{
                "kind": "coverage",
                "events": ["road_accident"],
                "when": [],
                "unparsed_condition": "",
                "quote": "Страховым случаем признаётся повреждение ТС в результате ДТП.",
            }]
        }, ensure_ascii=False),
        json.dumps({
            "rules": [{
                "kind": "exclusion",
                "events": ["road_accident"],
                "when": [{"fact": "driver_intoxicated", "equals": True}],
                "unparsed_condition": "",
                "quote": "если водитель был в состоянии опьянения",
            }]
        }, ensure_ascii=False),
    ]

    client1 = FakeGigaChat(lambda _req, n: _fake_response(payloads[n - 1], tokens=100))
    doc1 = _sample_doc()
    cache_dir = tmp_path / "cache"

    extract.extract_document(doc1, client=client1, cache_dir=cache_dir)
    assert len(client1.calls) == 2
    assert doc1["errors"] == []
    assert doc1["tokens"] == 200
    assert doc1["cache_hits"] == 0
    assert "Токенов: 200" in capsys.readouterr().out

    # Второй прогон с новым клиентом: оба пункта должны взяться из кэша без вызовов API.
    client2 = FakeGigaChat(lambda _req, _n: (_ for _ in ()).throw(AssertionError("не должно вызываться")))
    doc2 = _sample_doc()
    extract.extract_document(doc2, client=client2, cache_dir=cache_dir)
    assert len(client2.calls) == 0
    assert doc2["tokens"] == 0
    assert doc2["cache_hits"] == 2
    assert doc2["rule_drafts"] == doc1["rule_drafts"]

    # Результат проходит через assemble.assemble и валиден по schema.py.
    assembled = assemble.assemble([doc2], insurer="Тест", synthetic=True)
    assert assembled["unresolved"] == []
    policy = PolicyModel.model_validate_json(assembled["policy"].model_dump_json())
    assert len(policy.rules) == 2
    assert all(r.quote_verified for r in policy.rules)


def test_extract_retries_twice_and_skips_failed_clause_without_crashing(tmp_path):
    """Битый JSON и ошибка API дают 2 повтора (всего 3 попытки), затем пропуск без падения."""
    attempts_for_41 = 0
    attempts_for_52 = 0

    def handler(req, _n):
        nonlocal attempts_for_41, attempts_for_52
        msg = req["messages"][1]["content"] if isinstance(req, dict) else req.messages[1].content
        if "Номер пункта: 4.1" in msg:
            attempts_for_41 += 1
            if attempts_for_41 < 3:
                return _fake_response("{broken json", tokens=10)
            return _fake_response(json.dumps({
                "rules": [{
                    "kind": "coverage",
                    "events": ["road_accident"],
                    "when": [],
                    "unparsed_condition": "",
                    "quote": "Страховым случаем признаётся повреждение ТС в результате ДТП.",
                }]
            }, ensure_ascii=False), tokens=50)
        attempts_for_52 += 1
        raise RuntimeError("GigaChat 503 timeout")

    client = FakeGigaChat(handler)
    sleeps = []
    doc = _sample_doc()
    extract.extract_document(doc, client=client, cache_dir=tmp_path / "cache", sleep_fn=sleeps.append)

    # 4.1 восстановился на 3-й попытке (2 повтора), 5.2 упал после 3 попыток и попал в errors.
    assert attempts_for_41 == 3
    assert attempts_for_52 == 3
    assert len(sleeps) == 4
    assert all(2.0 <= d <= 3.0 for d in sleeps)
    assert doc["tokens"] == 70
    assert doc["aborted"] is False
    assert len(doc["errors"]) == 1
    assert doc["errors"][0]["clause_id"] == "5.2"
    assert doc["errors"][0]["attempts"] == 3
    assert "rules" in doc["rule_drafts"]["4.1"]
    assert "error" in doc["rule_drafts"]["5.2"]

    # Сборка не падает: валидное правило 4.1 попадает в модель, 5.2 — в unresolved.
    assembled = assemble.assemble([doc], insurer="Тест", synthetic=True)
    assert len(assembled["policy"].rules) == 1
    assert any(u["clause_id"] == "5.2" for u in assembled["unresolved"])


def test_extract_works_with_pipeline_document_from_pdf(tmp_path):
    doc = pipeline.document_from_pdf(SYNTH_RULES_PDF, "synthetic_rules", "rules")
    doc["to_extract"] = ["4.1", "5.2"]

    def handler(req, _n):
        msg = req["messages"][1]["content"] if isinstance(req, dict) else req.messages[1].content
        if "Номер пункта: 4.1" in msg:
            return _fake_response(json.dumps({
                "rules": [{
                    "kind": "coverage",
                    "events": ["road_accident"],
                    "when": [],
                    "unparsed_condition": "",
                    "quote": "в результате дорожно-транспортного происшествия",
                }]
            }, ensure_ascii=False), tokens=80)
        return _fake_response(json.dumps({
            "rules": [{
                "kind": "exclusion",
                "events": ["road_accident", "theft", "fire", "natural", "third_party"],
                "when": [{"fact": "driver_intoxicated", "equals": True}],
                "unparsed_condition": "",
                "quote": "в состоянии алкогольного, наркотического или иного токсического опьянения",
            }]
        }, ensure_ascii=False), tokens=90)

    client = FakeGigaChat(handler)
    extract.extract_document(doc, client=client, cache_dir=tmp_path / "cache")
    assembled = assemble.assemble([doc], insurer="СеверПолис", synthetic=True)
    assert assembled["unresolved"] == []
    assert len(assembled["policy"].rules) == 2
    assert all(r.quote_verified for r in assembled["policy"].rules)


def test_extract_cli_and_other_kind(tmp_path):
    """CLI extract.py сохраняет валидный PolicyModel JSON и поддерживает kind=other."""
    cache_dir = tmp_path / "cache"
    doc = pipeline.document_from_pdf(SYNTH_RULES_PDF, "sev", "rules")

    # Прогреваем кэш поддельным клиентом, чтобы CLI отработал полностью без сети
    def handler(req, _n):
        msg = req["messages"][1]["content"] if isinstance(req, dict) else req.messages[1].content
        if "Номер пункта: 4.1" in msg:
            return _fake_response(json.dumps({
                "rules": [{
                    "kind": "coverage",
                    "events": ["road_accident"],
                    "when": [],
                    "unparsed_condition": "",
                    "quote": "в результате дорожно-транспортного происшествия",
                }]
            }, ensure_ascii=False), tokens=40)
        if "Номер пункта: 5.4" in msg:
            return _fake_response(json.dumps({
                "rules": [{
                    "kind": "other",
                    "events": ["road_accident"],
                    "when": [],
                    "unparsed_condition": "уведомить страховщика не позднее 2 рабочих дней",
                    "quote": "уведомить страховщика о событии не позднее 2 рабочих дней",
                    "topic": "obligation",
                }]
            }, ensure_ascii=False), tokens=40)
        return _fake_response(json.dumps({"rules": []}), tokens=20)

    extract.extract_document(doc, client=FakeGigaChat(handler), cache_dir=cache_dir)

    out_path = tmp_path / "cards" / "sev.json"
    rc = extract.main([
        str(SYNTH_RULES_PDF),
        "--doc-id", "sev",
        "--role", "rules",
        "--out", str(out_path),
        "--cache-dir", str(cache_dir),
        "--synthetic",
    ])
    assert rc == 0
    assert out_path.exists()
    model = PolicyModel.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert len(model.rules) == 1
    assert model.rules[0].source.clause_id == "4.1"


def test_cache_key_includes_schema_and_temperature(tmp_path):
    """Изменение JSON-схемы или температуры даёт другой ключ кэша."""
    schema_a = {"type": "object", "properties": {"a": {"type": "string"}}}
    schema_b = {"type": "object", "properties": {"b": {"type": "string"}}}

    k1 = extract._cache_key("GigaChat-3-Ultra", "prompt", "текст", schema_a, 0.01)
    k2 = extract._cache_key("GigaChat-3-Ultra", "prompt", "текст", schema_b, 0.01)
    k3 = extract._cache_key("GigaChat-3-Ultra", "prompt", "текст", schema_a, 0.2)
    assert k1 != k2
    assert k1 != k3

    cache_dir = tmp_path / "cache"
    client1 = FakeGigaChat(lambda _req, _n: _fake_response(json.dumps({"rules": []}), tokens=30))
    extract.extract_document(_sample_doc(), client=client1, cache_dir=cache_dir, temperature=0.01)
    assert len(client1.calls) == 2

    # Другая температура -> промах кэша, вызываем клиента снова.
    client2 = FakeGigaChat(lambda _req, _n: _fake_response(json.dumps({"rules": []}), tokens=30))
    extract.extract_document(_sample_doc(), client=client2, cache_dir=cache_dir, temperature=0.2)
    assert len(client2.calls) == 2


def _doc_with_n_clauses(n: int) -> dict:
    clauses = [
        {
            "clause_id": f"5.{i}",
            "parent_id": "5",
            "title": "Исключения",
            "text": f"Не является страховым случаем ситуация номер {i} в договоре.",
            "page": 1,
            "refs": [],
        }
        for i in range(1, n + 1)
    ]
    return {
        "doc_id": "many_rules",
        "doc_role": "rules",
        "clauses": clauses,
        "to_extract": [c["clause_id"] for c in clauses],
    }


def test_stops_after_five_consecutive_errors_and_prints_hint(tmp_path, capsys):
    """5 пунктов подряд с ошибкой останавливают прогон и печатают подсказку про ключ и квоту."""
    doc = _doc_with_n_clauses(7)
    sleeps = []

    def always_fail(_req, _n):
        raise RuntimeError("401 Unauthorized / quota exceeded")

    client = FakeGigaChat(always_fail)
    extract.extract_document(doc, client=client, cache_dir=tmp_path / "cache", sleep_fn=sleeps.append)
    out = capsys.readouterr().out

    assert doc["aborted"] is True
    assert len(doc["errors"]) == 5
    assert len(client.calls) == 5 * 3  # по 3 попытки на 5 пунктов; 6-й и 7-й не вызывались
    assert "5.6" not in doc["rule_drafts"]
    assert "5.7" not in doc["rule_drafts"]
    assert len(sleeps) == 5 * 2
    assert all(2.0 <= d <= 3.0 for d in sleeps)
    assert "проверь ключ GIGACHAT_CREDENTIALS и квоту" in out


def test_success_resets_consecutive_errors_counter(tmp_path):
    """Успешный пункт сбрасывает счётчик подряд идущих ошибок (4 ошибки + 1 успех + 4 ошибки не стопают)."""
    doc = _doc_with_n_clauses(9)
    sleeps = []

    def handler(req, _n):
        msg = req["messages"][1]["content"] if isinstance(req, dict) else req.messages[1].content
        if "Номер пункта: 5.5" in msg:
            return _fake_response(json.dumps({"rules": []}), tokens=25)
        raise RuntimeError("temporary error")

    client = FakeGigaChat(handler)
    extract.extract_document(doc, client=client, cache_dir=tmp_path / "cache", sleep_fn=sleeps.append)

    assert doc["aborted"] is False
    assert len(doc["errors"]) == 8
    assert doc["rule_drafts"]["5.5"] == {"rules": []}
    assert "5.9" in doc["rule_drafts"]


def test_main_returns_2_and_does_not_write_out_on_abort(tmp_path, capsys):
    """Если клиент всегда падает, main возвращает 2, не создаёт --out и печатает обрезанную ошибку."""
    out_path = tmp_path / "cards" / "sev.json"
    long_tail = "X" * 250

    def always_fail(_req, _n):
        raise RuntimeError(f"429 Too Many Requests: {long_tail}")

    rc = extract.main(
        [
            str(SYNTH_RULES_PDF),
            "--doc-id", "sev",
            "--role", "rules",
            "--out", str(out_path),
            "--cache-dir", str(tmp_path / "cache"),
        ],
        client=FakeGigaChat(always_fail),
        sleep_fn=lambda _d: None,
    )
    out = capsys.readouterr().out

    assert rc == 2
    assert not out_path.exists()
    assert "проверь ключ GIGACHAT_CREDENTIALS и квоту" in out
    assert "429 Too Many Requests" in out
    assert "карточка НЕ записана" in out
    # Последняя ошибка обрезается до 200 символов (хвост из 250 'X' целиком не попадает)
    assert long_tail not in out




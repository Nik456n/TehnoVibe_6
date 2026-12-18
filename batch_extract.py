"""Пакетное извлечение страховых правил из 20 пунктов для сравнения моделей GigaChat.

Запуск из корня проекта:
    python batch_extract.py clauses_test.txt --model GigaChat-2-Max

Переменная GIGACHAT_CREDENTIALS и при необходимости GIGACHAT_CA_BUNDLE_FILE
должны быть заданы в окружении. Секреты не хранить в репозитории.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError


ROOT = Path(__file__).resolve().parent
PROMPT_PATH = ROOT / "prompt.txt"
RESULTS_DIR = ROOT / "batch_results"
EVAL_DIR = ROOT / "data" / "model_eval"  # наборы пунктов и файлы ручной проверки

def build_contract():
    """Подключает enum и модели из schema.py и строит JSON Schema для GigaChat."""
    from schema import DRAFT_KINDS, OTHER_TOPICS, Condition, Event, Fact

    schema = {
        "type": "object",
        "properties": {
            "rules": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": list(DRAFT_KINDS)},
                        "events": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": [e.value for e in Event]}},
                        "when": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "fact": {"type": "string", "enum": [f.value for f in Fact]},
                                    "equals": {"type": "boolean"},
                                },
                                "required": ["fact", "equals"],
                            },
                        },
                        "unparsed_condition": {"type": "string"},
                        "quote": {"type": "string"},
                        # Только для kind=other; пустая строка = тема не указана.
                        "topic": {"type": "string", "enum": ["", *OTHER_TOPICS]},
                    },
                    "required": ["kind", "events", "when", "unparsed_condition", "quote"],
                },
            }
        },
        "required": ["rules"],
    }

    class ExtractedRule(BaseModel):
        kind: Literal["coverage", "exclusion", "carve_back", "other"]
        events: list[Event]
        when: list[Condition]
        unparsed_condition: str
        quote: str
        topic: Literal["", "deductible", "contract_condition", "premium_refund", "obligation"] = ""

    class Extraction(BaseModel):
        rules: list[ExtractedRule]

    return schema, Extraction


def set_name(input_path: Path) -> str:
    """clauses_test.txt -> test, clauses_check.txt -> check: у каждого набора свои файлы результатов."""
    stem = input_path.stem
    return stem[len("clauses_"):] if stem.startswith("clauses_") else stem


def review_path_for(input_path: Path) -> Path:
    return EVAL_DIR / f"review_{set_name(input_path)}.csv"


def normalize(value: str) -> str:
    """Нормализация только для проверки цитаты; исходный текст не меняется."""
    return " ".join(unicodedata.normalize("NFKC", value).replace("\u00ad", "").split())


def load_points(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: ожидается JSON-объект с массивом points: {exc}") from exc
    points = data.get("points") if isinstance(data, dict) else None
    if not isinstance(points, list) or not points:
        raise ValueError("В файле должен быть непустой массив points.")
    ids = [p.get("point_id") for p in points]
    if len(ids) != len(set(ids)):
        raise ValueError("В наборе есть повторяющиеся point_id.")
    for p in points:
        if not p.get("point_id") or not p.get("text") or not p.get("document"):
            raise ValueError("У каждого пункта должны быть point_id, document и text.")
    return points


def make_user_message(point: dict[str, Any]) -> str:
    doc = point["document"]
    pages = ", ".join(str(x) for x in point.get("pdf_pages", [])) or "не указана"
    return (
        "Извлеки правила только из текста одного пункта ниже. Метаданные нужны для идентификации; "
        "не включай их в JSON-ответ.\n\n"
        f"ID тестового пункта: {point['point_id']}\n"
        f"Страховщик: {doc.get('insurer', '')}\n"
        f"Документ: {doc.get('document_title', '')}\n"
        f"Редакция документа: {doc.get('edition', '')}\n"
        f"Номер пункта: {point.get('clause_id', '')}\n"
        f"Страница PDF: {pages}\n\n"
        "Текст пункта (единственный источник для извлечения):\n"
        f"{point['text']}"
    )


def call_model(client: Any, model: str, system_prompt: str, point: dict[str, Any], temperature: float, schema: dict[str, Any], extraction_model: Any, Chat: Any, Messages: Any, MessagesRole: Any) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {
        "point_id": point["point_id"],
        "seconds": 0.0,
        "tokens": 0,
        "schema_ok": False,
        "quote_found": False,
        "rules": [],
        "error": "",
    }
    try:
        response = client.chat(Chat(
            model=model,
            temperature=temperature,
            messages=[
                Messages(role=MessagesRole.SYSTEM, content=system_prompt),
                Messages(role=MessagesRole.USER, content=make_user_message(point)),
            ],
            response_format={"type": "json_schema", "schema": schema, "strict": True},
        ))
        result["tokens"] = getattr(response.usage, "total_tokens", 0) or 0
        raw = response.choices[0].message.content
        result["raw"] = raw
        parsed = extraction_model.model_validate_json(raw)
        result["schema_ok"] = True
        result["rules"] = [rule.model_dump(mode="json") for rule in parsed.rules]
        source_text = normalize(point["text"])
        quote_checks = [bool(rule.quote.strip()) and normalize(rule.quote) in source_text for rule in parsed.rules]
        # Пустой массив правил не является ошибкой цитирования; семантику оценивает человек.
        result["quote_found"] = all(quote_checks) if quote_checks else True
    except (ValidationError, ValueError, TypeError) as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
    except Exception as exc:  # фиксируем сбои API, чтобы прогон не обрывался на одном пункте
        result["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
    finally:
        result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def read_existing_review(review_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not review_path.exists():
        return {}
    with review_path.open(encoding="utf-8-sig", newline="") as f:
        return {(r.get("model", ""), r.get("point_id", "")): r for r in csv.DictReader(f)}


def write_review(review_path: Path, model: str, points: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    old = read_existing_review(review_path)
    by_id = {p["point_id"]: p for p in points}
    for result in results:
        point = by_id[result["point_id"]]
        key = (model, result["point_id"])
        previous = old.get(key, {})
        new_rules_json = json.dumps(result["rules"], ensure_ascii=False)
        # Ручные оценки переносим только если ответ модели не изменился: иначе они относятся к старому прогону.
        if previous.get("rules_json") != new_rules_json:
            previous = {}
        doc = point["document"]
        old[key] = {
            "model": model,
            "point_id": result["point_id"],
            "insurer": doc.get("insurer", ""),
            "clause_id": str(point.get("clause_id", "")),
            "pdf_pages": ",".join(str(x) for x in point.get("pdf_pages", [])),
            "schema_ok": str(result["schema_ok"]).lower(),
            "quote_found": str(result["quote_found"]).lower(),
            "manual_ok": previous.get("manual_ok", ""),
            "issue_type": previous.get("issue_type", ""),
            "review_note": previous.get("review_note", ""),
            "rules_json": new_rules_json,
            "error": result["error"],
        }
    fields = ["model", "point_id", "insurer", "clause_id", "pdf_pages", "schema_ok", "quote_found", "manual_ok", "issue_type", "review_note", "rules_json", "error"]
    with review_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key in sorted(old):
            writer.writerow(old[key])


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка одной модели GigaChat на всех пунктах тестового набора.")
    parser.add_argument("input", nargs="?", default="clauses_test.txt", help="JSON-файл набора пунктов; по умолчанию clauses_test.txt")
    parser.add_argument("--model", required=True, help="Точный ID модели GigaChat")
    parser.add_argument("--temperature", type=float, default=0.01)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
        if not input_path.exists() and (EVAL_DIR / args.input).exists():
            input_path = EVAL_DIR / args.input  # короткое имя набора: clauses_test.txt
    if not input_path.exists():
        parser.error(f"Не найден файл тестовых пунктов: {input_path}")
    if not PROMPT_PATH.exists():
        parser.error(f"Не найден системный промпт: {PROMPT_PATH}")
    if not __import__("os").environ.get("GIGACHAT_CREDENTIALS"):
        parser.error("Не задана переменная окружения GIGACHAT_CREDENTIALS. Установите ключ локально; не вставляйте его в код и Git.")

    try:
        points = load_points(input_path)
    except ValueError as exc:
        parser.error(str(exc))
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    RESULTS_DIR.mkdir(exist_ok=True)

    try:
        from gigachat import GigaChat
        from gigachat.models import Chat, Messages, MessagesRole
        schema, extraction_model = build_contract()
    except ImportError as exc:
        parser.error(f"Не установлена зависимость или недоступен schema.py: {exc}. Установите gigachat и запустите из корня проекта.")

    results = []
    print(f"Модель: {args.model}")
    print(f"Тестовых пунктов: {len(points)}")
    try:
        with GigaChat(timeout=120) as client:
            for index, point in enumerate(points, 1):
                print(f"[{index:02d}/{len(points)}] {point['point_id']} ({point['clause_id']}) ...", flush=True)
                result = call_model(client, args.model, system_prompt, point, args.temperature, schema, extraction_model, Chat, Messages, MessagesRole)
                results.append(result)
                status = "OK" if result["schema_ok"] else "ОШИБКА"
                quote_status = "цитата OK" if result["quote_found"] else "цитата НЕ найдена"
                print(f"    {status}; {quote_status}; {result['seconds']:.2f} с; {result['tokens']} токенов {result['error']}")
    except Exception as exc:
        print(f"Не удалось продолжить работу с GigaChat: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    review_path = review_path_for(input_path)
    result_path = RESULTS_DIR / f"{safe_model}_{set_name(input_path)}.json"
    payload = {
        "model": args.model,
        "input": input_path.name,
        "points_total": len(points),
        "results": results,
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_review(review_path, args.model, points, results)

    schema_fail = sum(not r["schema_ok"] for r in results)
    quote_fail = sum(r["schema_ok"] and not r["quote_found"] for r in results)
    total_seconds = round(sum(r["seconds"] for r in results), 2)
    total_tokens = sum(r["tokens"] for r in results)
    print("\nИТОГ ПРОГОНА")
    print(f"Модель: {args.model}")
    print(f"Пунктов обработано: {len(results)} из {len(points)}")
    print(f"Цитата не найдена: {quote_fail}")
    print(f"Без ответа / не по схеме: {schema_fail}")
    print(f"Секунд (сумма запросов): {total_seconds}")
    print(f"Токенов (сумма): {total_tokens}")
    print(f"Результаты: {result_path.relative_to(ROOT)}")
    print(f"Таблица ручной проверки: {review_path.name}")
    print(f"Заполните manual_ok значениями yes/no и при необходимости issue_type/review_note в {review_path.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

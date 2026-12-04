"""Пробник GigaChat API: что реально умеет наш ключ.

Подготовка (один раз):
  pip install gigachat pydantic
  1) developers.sber.ru -> личный кабинет -> проект GigaChat API -> ключ авторизации
  2) корневой сертификат Минцифры: https://www.gosuslugi.ru/crt
  3) переменные окружения (ключ в репозиторий НЕ коммитить):
     Linux/macOS:  export GIGACHAT_CREDENTIALS='<ключ>'
                   export GIGACHAT_CA_BUNDLE_FILE='/путь/russian_trusted_root_ca_pem.crt'
     PowerShell:   $env:GIGACHAT_CREDENTIALS='<ключ>'
                   $env:GIGACHAT_CA_BUNDLE_FILE='C:\\путь\\russian_trusted_root_ca_pem.crt'

Запуск из корня репозитория (рядом должен лежать schema.py):
  python probe_gigachat.py                          # покажет доступные модели
  python probe_gigachat.py --model GigaChat-2-Max   # извлечение + проверка параллельности
  (повторить для каждой модели из списка; файлы не затирают друг друга)

Результат печатается и сохраняется в reports/probe_<модель>.json — эти файлы прислать тимлиду.
"""
import argparse
import json
import pathlib
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole
from pydantic import BaseModel

from schema import Condition, Event, Fact

# Учебный пункт, придуман для проверки. Ожидаем: исключение (driver_listed = false)
# и «за исключением эвакуации» — carve_back с условием вне словаря.
CLAUSE = (
    "4.2.3. Не является страховым случаем повреждение транспортного средства в результате "
    "дорожно-транспортного происшествия, если им управляло лицо, не указанное в договоре "
    "страхования, за исключением случаев эвакуации транспортного средства."
)

SYSTEM = (
    "Ты извлекаешь правила из пункта правил страхования КАСКО. Верни все правила пункта. "
    "kind: coverage — покрытие, exclusion — исключение, carve_back — оговорка «за исключением», "
    "отменяющая исключение. В when используй только перечисленные обстоятельства. Если условие "
    "ими не выражается, опиши его в unparsed_condition, иначе оставь там пустую строку. "
    "quote — дословный фрагмент пункта без изменений. Ничего не добавляй от себя."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["coverage", "exclusion", "carve_back"]},
                    "events": {"type": "array", "items": {"type": "string", "enum": [e.value for e in Event]}},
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
                },
                "required": ["kind", "events", "when", "unparsed_condition", "quote"],
            },
        }
    },
    "required": ["rules"],
}


class ExtractedRule(BaseModel):
    kind: Literal["coverage", "exclusion", "carve_back"]
    events: list[Event]
    when: list[Condition]
    unparsed_condition: str
    quote: str


class Extraction(BaseModel):
    rules: list[ExtractedRule]


def normalize(text: str) -> str:
    """Единая нормализация для проверки цитат: пробелы, переносы, мягкие дефисы."""
    return " ".join(unicodedata.normalize("NFKC", text).replace("\u00ad", "").split())


def extract(client, model: str, temperature: float) -> dict:
    chat = Chat(
        model=model,
        temperature=temperature,
        messages=[
            Messages(role=MessagesRole.SYSTEM, content=SYSTEM),
            Messages(role=MessagesRole.USER, content=CLAUSE),
        ],
        response_format={"type": "json_schema", "schema": SCHEMA, "strict": True},
    )
    started = time.perf_counter()
    try:
        resp = client.chat(chat)
        raw = resp.choices[0].message.content
        out = {"seconds": round(time.perf_counter() - started, 2), "tokens": resp.usage.total_tokens, "raw": raw}
        parsed = Extraction.model_validate_json(raw)
        out["schema_ok"] = True
        out["rules"] = [r.model_dump(mode="json") for r in parsed.rules]
        out["quotes_ok"] = [normalize(r.quote) in normalize(CLAUSE) for r in parsed.rules]
    except Exception as exc:  # пробнику важно записать любую ошибку
        out = locals().get("out", {"seconds": round(time.perf_counter() - started, 2)})
        out["schema_ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.01)
    args = ap.parse_args()

    with GigaChat(timeout=120) as client:
        models = [m.id_ for m in client.get_models().data]
        print("Доступные модели:", ", ".join(models))
        if not args.model:
            return

        result = {"model": args.model, "available": models}
        result["runs"] = [extract(client, args.model, args.temperature) for _ in range(args.runs)]
        for i, run in enumerate(result["runs"], 1):
            print(f"прогон {i}: schema_ok={run['schema_ok']} quotes_ok={run.get('quotes_ok')} "
                  f"сек={run['seconds']} токенов={run.get('tokens')} {run.get('error', '')}")
        answers = {json.dumps(r.get("rules"), sort_keys=True, ensure_ascii=False) for r in result["runs"]}
        result["distinct_answers"] = len(answers)

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            pair = list(pool.map(lambda _: extract(client, args.model, args.temperature), range(2)))
        result["parallel"] = {"total_seconds": round(time.perf_counter() - started, 2), "calls": pair}
        print(f"разных ответов за {args.runs} прогонов: {result['distinct_answers']}")
        print(f"2 запроса одновременно: всего {result['parallel']['total_seconds']} с, "
              f"по отдельности {[c['seconds'] for c in pair]}, ошибки {[c.get('error') for c in pair]}")

    path = pathlib.Path("reports") / f"probe_{re.sub(r'[^A-Za-z0-9._-]', '_', args.model)}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено в {path}")


if __name__ == "__main__":
    main()

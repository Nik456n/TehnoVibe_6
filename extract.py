"""Извлечение черновиков правил из PDF через GigaChat-3-Ultra с кэшем и повторами.

Запуск из консоли:
    python extract.py data/raw/X.pdf --doc-id X --role rules --out data/cards/X.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any, Callable

from pydantic import ValidationError

import assemble
import batch_extract
import pipeline

ROOT = pathlib.Path(__file__).resolve().parent
PROMPT_PATH = ROOT / "prompt.txt"
DEFAULT_MODEL = "GigaChat-3-Ultra"
DEFAULT_CACHE_DIR = pathlib.Path("cache")
DEFAULT_RETRY_DELAY = 2.5
DEFAULT_MAX_CONSECUTIVE_ERRORS = 5


def _cache_key(
    model: str,
    system_prompt: str,
    clause_text: str,
    schema: dict[str, Any],
    temperature: float,
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": system_prompt,
            "schema": json.dumps(schema, ensure_ascii=False, sort_keys=True),
            "temperature": float(temperature),
            "text": clause_text,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_user_message(doc: dict[str, Any], clause: dict[str, Any]) -> str:
    return (
        "Извлеки правила только из текста одного пункта ниже. Метаданные нужны для идентификации; "
        "не включай их в JSON-ответ.\n\n"
        f"ID документа: {doc.get('doc_id', '')}\n"
        f"Роль документа: {doc.get('doc_role', '')}\n"
        f"Номер пункта: {clause.get('clause_id', '')}\n"
        f"Раздел: {clause.get('title', '')}\n"
        f"Страница PDF: {clause.get('page', '')}\n\n"
        "Текст пункта (единственный источник для извлечения):\n"
        f"{clause.get('text', '')}"
    )


def _build_chat_request(
    model: str,
    temperature: float,
    system_prompt: str,
    user_message: str,
    schema: dict[str, Any],
) -> Any:
    try:
        from gigachat.models import Chat, Messages, MessagesRole

        return Chat(
            model=model,
            temperature=temperature,
            messages=[
                Messages(role=MessagesRole.SYSTEM, content=system_prompt),
                Messages(role=MessagesRole.USER, content=user_message),
            ],
            response_format={"type": "json_schema", "schema": schema, "strict": True},
        )
    except ImportError:
        return {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "response_format": {"type": "json_schema", "schema": schema, "strict": True},
        }


def _read_cache(cache_file: pathlib.Path, extraction_model: Any) -> list[dict[str, Any]] | None:
    if not cache_file.exists():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        parsed = extraction_model.model_validate({"rules": data["rules"]})
        return [rule.model_dump(mode="json") for rule in parsed.rules]
    except Exception:
        return None


def _write_cache(cache_file: pathlib.Path, model: str, clause_id: str, rules: list[dict[str, Any]]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "clause_id": clause_id, "rules": rules}
    cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_single_clause(
    client: Any,
    model: str,
    temperature: float,
    system_prompt: str,
    doc: dict[str, Any],
    clause: dict[str, Any],
    schema: dict[str, Any],
    extraction_model: Any,
    retries: int,
    *,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]] | None, int, str]:
    user_message = _build_user_message(doc, clause)
    total_tokens = 0
    last_error = ""

    for attempt in range(retries + 1):
        try:
            req = _build_chat_request(model, temperature, system_prompt, user_message, schema)
            response = client.chat(req)
            usage = getattr(response, "usage", None)
            total_tokens += getattr(usage, "total_tokens", 0) or 0
            raw = response.choices[0].message.content
            if not isinstance(raw, str):
                raise ValueError(f"Ожидалась JSON-строка, получено {type(raw).__name__}")
            parsed = extraction_model.model_validate_json(raw)
            return [rule.model_dump(mode="json") for rule in parsed.rules], total_tokens, ""
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:500]}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:500]}"

        if attempt < retries and retry_delay > 0:
            sleep_fn(retry_delay)

    return None, total_tokens, last_error


def extract_document(
    doc: dict[str, Any],
    client: Any = None,
    cache_dir: str | pathlib.Path | None = DEFAULT_CACHE_DIR,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.01,
    retries: int = 2,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    max_consecutive_errors: int = DEFAULT_MAX_CONSECUTIVE_ERRORS,
    sleep_fn: Callable[[float], None] = time.sleep,
    prompt_path: str | pathlib.Path = PROMPT_PATH,
) -> dict[str, Any]:
    """Извлекает правила для каждого пункта из `doc["to_extract"]` и кладёт их в `doc["rule_drafts"]`.

    Возвращает тот же словарь `doc`, дополненный полями `rule_drafts`, `errors`, `tokens`,
    `cache_hits`, `aborted`.
    """
    system_prompt = pathlib.Path(prompt_path).read_text(encoding="utf-8")
    schema, extraction_model = batch_extract.build_contract()

    clauses_by_id = {str(c["clause_id"]): c for c in doc.get("clauses") or []}
    to_extract = [str(cid) for cid in (doc.get("to_extract") or [])]

    cache_root = pathlib.Path(cache_dir) if cache_dir is not None else None
    rule_drafts: dict[str, dict[str, Any]] = dict(doc.get("rule_drafts") or {})
    errors: list[dict[str, Any]] = []
    total_tokens = 0
    cache_hits = 0
    consecutive_errors = 0
    aborted = False

    own_client = None
    active_client = client
    try:
        for cid in to_extract:
            clause = clauses_by_id.get(cid)
            if clause is None:
                err = f"Пункт {cid!r} отсутствует в doc['clauses']"
                errors.append({"clause_id": cid, "error": err, "attempts": 0})
                rule_drafts[cid] = {"error": err}
                continue

            clause_text = str(clause.get("text") or "")
            if not clause_text.strip():
                rule_drafts[cid] = {"rules": []}
                continue

            cache_file = (
                cache_root / f"{_cache_key(model, system_prompt, clause_text, schema, temperature)}.json"
                if cache_root is not None
                else None
            )
            if cache_file is not None:
                cached = _read_cache(cache_file, extraction_model)
                if cached is not None:
                    rule_drafts[cid] = {"rules": cached}
                    cache_hits += 1
                    continue

            if active_client is None:
                if not os.environ.get("GIGACHAT_CREDENTIALS"):
                    raise RuntimeError(
                        "Не задана переменная окружения GIGACHAT_CREDENTIALS."
                    )
                from gigachat import GigaChat

                own_client = GigaChat(timeout=120)
                active_client = own_client.__enter__()

            rules, tokens, err = _extract_single_clause(
                active_client,
                model,
                temperature,
                system_prompt,
                doc,
                clause,
                schema,
                extraction_model,
                retries,
                retry_delay=retry_delay,
                sleep_fn=sleep_fn,
            )
            total_tokens += tokens

            if rules is not None:
                consecutive_errors = 0
                rule_drafts[cid] = {"rules": rules}
                if cache_file is not None:
                    _write_cache(cache_file, model, cid, rules)
            else:
                consecutive_errors += 1
                errors.append({
                    "clause_id": cid,
                    "error": err,
                    "attempts": retries + 1,
                })
                rule_drafts[cid] = {"error": err}
                if consecutive_errors >= max_consecutive_errors:
                    aborted = True
                    print(
                        f"Остановлено: {consecutive_errors} пунктов подряд закончились ошибкой — "
                        f"проверь ключ GIGACHAT_CREDENTIALS и квоту. Последняя ошибка: {err[:200]}"
                    )
                    break
    finally:
        if own_client is not None:
            own_client.__exit__(None, None, None)

    doc["rule_drafts"] = rule_drafts
    doc["errors"] = errors
    doc["tokens"] = total_tokens
    doc["cache_hits"] = cache_hits
    doc["aborted"] = aborted

    print(
        f"Токенов: {total_tokens} "
        f"(пунктов: {len(to_extract)}, из кэша: {cache_hits}, ошибок: {len(errors)})"
    )
    return doc


def main(
    argv: list[str] | None = None,
    *,
    client: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Извлечение карточек правил из PDF через GigaChat")
    parser.add_argument("pdf_path", type=pathlib.Path, help="Путь к PDF-документу")
    parser.add_argument("--doc-id", required=True, help="Идентификатор документа")
    parser.add_argument(
        "--role",
        required=True,
        choices=["policy", "addendum", "rules"],
        help="Роль документа (policy, addendum, rules)",
    )
    parser.add_argument("--out", required=True, type=pathlib.Path, help="Куда сохранить JSON с карточками")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Модель GigaChat (по умолчанию {DEFAULT_MODEL})")
    parser.add_argument("--temperature", type=float, default=0.01, help="Температура генерации")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE_DIR, help="Папка кэша")
    parser.add_argument("--insurer", default=None, help="Название страховщика для PolicyModel")
    parser.add_argument("--synthetic", action="store_true", help="Пометить документ как учебный")
    args = parser.parse_args(argv)

    doc = pipeline.document_from_pdf(args.pdf_path, args.doc_id, args.role)
    extract_document(
        doc,
        client=client,
        cache_dir=args.cache_dir,
        model=args.model,
        temperature=args.temperature,
        sleep_fn=sleep_fn,
    )
    if doc.get("aborted"):
        print("Прогон остановлен, карточка НЕ записана. Запусти ещё раз: успешные пункты возьмутся из кэша.")
        return 2
    assembled = assemble.assemble(
        [doc],
        insurer=args.insurer or args.doc_id,
        synthetic=args.synthetic,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        assembled["policy"].model_dump_json(indent=2),
        encoding="utf-8",
    )
    print(
        f"OK: {args.out} (правил: {len(assembled['policy'].rules)}, "
        f"other_notes: {len(assembled['other_notes'])}, "
        f"unresolved: {len(assembled['unresolved'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

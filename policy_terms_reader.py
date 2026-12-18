"""Чтение условий полиса из PDF: какие риски застрахованы, страховая сумма, франшиза.

Принцип тот же, что во всём проекте: нейросеть находит, код решает. Модель отвечает списками
находок, у каждой есть номер пункта и цитата. Код принимает находку, только если цитата
дословно есть в этом пункте, а число (сумма, франшиза) стоит в самой цитате. Всё остальное
отбрасывается, и по этому полю клиента спросят на экране: нет цитаты, нет утверждения.

Промпт правил (prompt.txt), схема (schema.py) и извлечение правил (extract.py) не затронуты:
это отдельный вызов со своим коротким промптом. Результат отдаётся в `assemble` как
`policy_terms` (так же, как лежат условия учебного полиса в demo_data), а `assemble` ещё раз
проверяет цитаты и берёт номер пункта и страницу от парсера.

Проверить на своём PDF (нужен GIGACHAT_CREDENTIALS):
    python policy_terms_reader.py путь/к/полису.pdf
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import time
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

from assemble import _is_quote_in_clause, normalize_text
from schema import Event

DEFAULT_MODEL = "GigaChat-3-Ultra"
MAX_CLAUSES = 14          # полис короткий: больше пунктов в запрос не берём
MAX_CLAUSE_CHARS = 3000
MAX_TOTAL_CHARS = 14000
MAX_SPAN_CHARS = 600      # цитата про все риски сразу не должна быть длиннее
MIN_QUOTE_CHARS = 10

_RELEVANT = re.compile(r"риск|страхов\w*\s+сумм|франшиз|страховы\w+\s+случа", re.IGNORECASE)

PROMPT_PATH = pathlib.Path(__file__).resolve().parent / "prompt_terms.txt"  # править можно без Python


class RiskDraft(BaseModel):
    events: list[Event]
    clause_id: str
    quote: str


class SumDraft(BaseModel):
    amount_rub: float
    clause_id: str
    quote: str


class DeductibleDraft(BaseModel):
    kind: Literal["unconditional", "conditional", "unknown"]
    amount_rub: float
    percent_of_sum: float
    events: list[Event]
    clause_id: str
    quote: str


class AbsentDraft(BaseModel):
    clause_id: str
    quote: str


class TermsDraft(BaseModel):
    risks: list[RiskDraft]
    sum_insured: list[SumDraft]
    deductibles: list[DeductibleDraft]
    deductible_absent: list[AbsentDraft]


def terms_schema() -> dict[str, Any]:
    """JSON Schema для GigaChat (строгий режим): все поля обязательны, необязательное передаётся пустым списком."""
    events = {"type": "array", "items": {"type": "string", "enum": [e.value for e in Event]}}
    string = {"type": "string"}
    number = {"type": "number"}

    def items(**props: Any) -> dict[str, Any]:
        return {"type": "array", "items": {"type": "object", "properties": props, "required": list(props)}}

    return {
        "type": "object",
        "properties": {
            "risks": items(events=events, clause_id=string, quote=string),
            "sum_insured": items(amount_rub=number, clause_id=string, quote=string),
            "deductibles": items(
                kind={"type": "string", "enum": ["unconditional", "conditional", "unknown"]},
                amount_rub=number, percent_of_sum=number, events=events, clause_id=string, quote=string,
            ),
            "deductible_absent": items(clause_id=string, quote=string),
        },
        "required": ["risks", "sum_insured", "deductibles", "deductible_absent"],
    }


# ---------- какие пункты отправлять ----------

def select_clauses(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Пункты, где есть слова про риски, страховую сумму или франшизу (в порядке документа)."""
    chosen: list[dict[str, Any]] = []
    total = 0
    for clause in doc.get("clauses") or []:
        text = str(clause.get("text") or "")
        if not _RELEVANT.search(f"{clause.get('title') or ''} {text}"):
            continue
        text = text[:MAX_CLAUSE_CHARS]
        if total + len(text) > MAX_TOTAL_CHARS or len(chosen) >= MAX_CLAUSES:
            break
        chosen.append({**clause, "text": text})
        total += len(text)
    return chosen


def build_user_message(clauses: list[dict[str, Any]]) -> str:
    parts = ["Текст полиса. Пункты разделены строками вида «[п. НОМЕР, стр. N] Заголовок».", ""]
    for clause in clauses:
        parts.append(f"[п. {clause.get('clause_id', '')}, стр. {clause.get('page', '')}] {clause.get('title') or ''}".rstrip())
        parts.append(str(clause.get("text") or ""))
        parts.append("")
    return "\n".join(parts)


# ---------- проверка находок кодом ----------

_NUMBER = re.compile(r"\d[\d\s\u00a0]*(?:[.,]\d+)?")


def numbers_in(text: str) -> list[float]:
    """Числа из текста: «2 500 000 ₽» -> 2500000, «1,5 %» -> 1.5."""
    found = []
    for raw in _NUMBER.findall(text):
        clean = re.sub(r"[\s\u00a0]", "", raw).replace(",", ".")
        try:
            found.append(float(clean))
        except ValueError:
            continue
    return found


def _has_number(value: float, quote: str) -> bool:
    return any(abs(n - value) < 0.005 for n in numbers_in(quote))


def _widen_quote(quote: str, clause_id: str, clauses: list[dict[str, Any]]) -> str:
    """Слишком короткую цитату расширяет соседними словами того же пункта.

    В таблице рисков модель часто цитирует одно слово («ДТП», «Угон», «Пожар»), а цитата короче
    MIN_QUOTE_CHARS не принимается. Расширенный текст по-прежнему дословно из полиса. Расширяем только
    в пункте, который назвала модель, и только если слово встречается в нём один раз: иначе неясно,
    какое именно вхождение она имела в виду.
    """
    short = normalize_text(quote)
    if not short or len(short) >= MIN_QUOTE_CHARS:
        return quote
    named = [c for c in clauses if str(c.get("clause_id")) == str(clause_id)]
    if len(named) != 1:
        return quote
    words = normalize_text(str(named[0].get("text") or "")).split(" ")
    target = short.split(" ")
    hits = [i for i in range(len(words) - len(target) + 1) if words[i:i + len(target)] == target]
    if len(hits) != 1:
        return quote
    start, end = hits[0], hits[0] + len(target)
    while len(" ".join(words[start:end])) < MIN_QUOTE_CHARS and (start > 0 or end < len(words)):
        if end < len(words):
            end += 1
        else:
            start -= 1
    widened = " ".join(words[start:end])
    return widened if len(widened) >= MIN_QUOTE_CHARS else quote


def _resolve_clause(clause_id: str, quote: str, clauses: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Пункт, в котором цитата стоит дословно. Номер от модели не обязателен: при ошибке ищем цитату сами."""
    if len(normalize_text(quote)) < MIN_QUOTE_CHARS:
        return None
    named = [c for c in clauses if str(c.get("clause_id")) == str(clause_id)]
    if len(named) == 1 and _is_quote_in_clause(quote, named[0]):
        return named[0]
    holders = [c for c in clauses if _is_quote_in_clause(quote, c)]
    return holders[0] if len(holders) == 1 else None


def _span(clause: dict[str, Any], quotes: list[str]) -> str | None:
    """Один непрерывный отрезок пункта, в который входят все цитаты. None, если он слишком длинный."""
    text = normalize_text(str(clause.get("text") or ""))
    title = normalize_text(str(clause.get("title") or ""))
    haystack = text if all(normalize_text(q) in text for q in quotes) else normalize_text(f"{title} {text}")
    starts, ends = [], []
    for quote in quotes:
        norm = normalize_text(quote)
        at = haystack.find(norm)
        if at < 0:
            return None
        starts.append(at)
        ends.append(at + len(norm))
    span = haystack[min(starts):max(ends)]
    return span if len(span) <= MAX_SPAN_CHARS else None


def _order(events: set[Event]) -> list[str]:
    return [e.value for e in Event if e in events]


def build_terms(draft: TermsDraft, doc: dict[str, Any]) -> dict[str, Any]:
    """Оставляет в ответе модели только то, что подтверждается текстом полиса.

    Возвращает `terms` (формат `policy_terms` для assemble), `sum_cite`, `risks_extra` (риски из других
    пунктов с цитатами), `notes` для экрана
    и `dropped` с причинами отказа (для отладки и тестов).
    """
    clauses = list(doc.get("clauses") or [])
    for group in (draft.risks, draft.sum_insured, draft.deductibles, draft.deductible_absent):
        for item in group:
            item.quote = _widen_quote(item.quote, item.clause_id, clauses)
    terms: dict[str, Any] = {}
    notes: list[str] = []
    dropped: list[dict[str, Any]] = []
    sum_cite: dict[str, Any] | None = None

    def drop(what: str, reason: str, quote: str) -> None:
        dropped.append({"what": what, "reason": reason, "quote": quote})

    # --- риски: берём пункт, где подтверждено больше всего событий ---
    by_clause: dict[str, list[tuple[RiskDraft, dict[str, Any]]]] = {}
    for risk in draft.risks:
        clause = _resolve_clause(risk.clause_id, risk.quote, clauses)
        if clause is None or not risk.events:
            drop("risk", "quote_not_found" if clause is None else "no_events", risk.quote)
            continue
        by_clause.setdefault(str(clause["clause_id"]), []).append((risk, clause))
    risks_extra: list[dict[str, Any]] = []

    def risk_group(entries: list[tuple[RiskDraft, dict[str, Any]]]) -> tuple[dict[str, Any], set[Event], str, bool]:
        """События пункта и один непрерывный отрезок текста, который их подтверждает (+ признак «прочитали часть»)."""
        group_clause = entries[0][1]
        group_events = {e for r, _ in entries for e in r.events}
        group_span = _span(group_clause, [r.quote for r, _ in entries])
        if group_span is not None:
            return group_clause, group_events, group_span, False
        # риски разбросаны по пункту: берём самую длинную цитату и её события
        longest = max(entries, key=lambda item: len(item[0].quote))[0]
        return group_clause, set(longest.events), longest.quote, True

    if by_clause:
        best_id = max(by_clause, key=lambda cid: len({e for r, _ in by_clause[cid] for e in r.events}))
        clause, events, span, partial = risk_group(by_clause[best_id])
        if partial:
            notes.append("Риски в полисе перечислены в разных местах пункта: мы прочитали только часть, проверьте список.")
        # В разбор уходит один пункт: цитата у набора рисков одна, и она должна подтверждать все его события.
        terms["selected_events"] = _order(events)
        terms["selected_events_clause_id"] = best_id
        terms["selected_events_quote"] = span
        # Риски из других пунктов тоже проверены по тексту: не выбрасываем, а отдаём экрану подтверждения,
        # чтобы клиент увидел их с цитатой и отметил одним кликом.
        for cid, others in by_clause.items():
            if cid == best_id:
                continue
            other_clause, other_events, other_span, other_partial = risk_group(others)
            if other_events <= events:
                for r, _ in others:
                    drop("risk", "same_risks_elsewhere", r.quote)
                continue
            risks_extra.append({
                "clause_id": cid,
                "page": other_clause.get("page"),
                "quote": other_span.strip(),
                "events": _order(other_events),
            })
            notes.append(f"Риски названы ещё и в пункте {cid}: мы отметили их тоже, проверьте список.")
            if other_partial:
                notes.append(f"В пункте {cid} риски перечислены в разных местах: мы прочитали только часть, проверьте список.")

    # --- страховая сумма ---
    for item in draft.sum_insured:
        clause = _resolve_clause(item.clause_id, item.quote, clauses)
        if clause is None:
            drop("sum", "quote_not_found", item.quote)
        elif item.amount_rub <= 0 or not _has_number(item.amount_rub, item.quote):
            drop("sum", "number_not_in_quote", item.quote)
        elif "sum_insured_rub" in terms and terms["sum_insured_rub"] == item.amount_rub:
            continue  # та же сумма названа ещё раз в другом пункте
        elif "sum_insured_rub" in terms:
            drop("sum", "second_sum", item.quote)
            terms.pop("sum_insured_rub")
            sum_cite = None
            notes.append("В полисе названы разные страховые суммы: укажите нужную сами.")
            break
        else:
            terms["sum_insured_rub"] = item.amount_rub
            sum_cite = {"clause_id": str(clause["clause_id"]), "page": clause.get("page"), "quote": item.quote.strip()}

    # --- франшиза: «нет» ≠ «не знаем», поэтому при любой неподтверждённой находке список не передаём ---
    good: list[dict[str, Any]] = []
    unsure = False
    for item in draft.deductibles:
        clause = _resolve_clause(item.clause_id, item.quote, clauses)
        by_sum = item.amount_rub > 0
        by_percent = item.percent_of_sum > 0
        size = item.amount_rub if by_sum else item.percent_of_sum
        if clause is None:
            drop("deductible", "quote_not_found", item.quote)
        elif by_sum == by_percent:
            drop("deductible", "size_unclear", item.quote)
        elif not _has_number(size, item.quote):
            drop("deductible", "number_not_in_quote", item.quote)
        elif item.kind == "unknown":
            drop("deductible", "kind_unknown", item.quote)
            notes.append("Франшиза в полисе найдена, но не названо, условная она или безусловная: укажите сами.")
        else:
            entry: dict[str, Any] = {
                "kind": item.kind,
                "events": _order(set(item.events)) or terms.get("selected_events") or [e.value for e in Event],
                "clause_id": str(clause["clause_id"]),
                "quote": item.quote.strip(),
            }
            entry["amount_rub" if by_sum else "percent_of_sum"] = size
            twin = next((g for g in good if set(g["events"]) & set(entry["events"])), None)
            if twin is None:
                good.append(entry)
            elif {k: twin.get(k) for k in ("kind", "amount_rub", "percent_of_sum")} != \
                    {k: entry.get(k) for k in ("kind", "amount_rub", "percent_of_sum")}:
                drop("deductible", "conflicting_deductibles", item.quote)
                notes.append("В полисе названы разные франшизы по одним и тем же рискам: укажите франшизу сами.")
                unsure = True
            else:  # та же франшиза названа ещё раз в другом пункте: берём первую
                twin["events"] = _order(set(twin["events"]) | set(entry["events"]))
            continue
        unsure = True
    absent = [a for a in draft.deductible_absent if _resolve_clause(a.clause_id, a.quote, clauses) is not None]
    if good and not unsure:
        terms["deductibles"] = good
    elif not good and not unsure and absent:
        terms["deductibles"] = []   # в полисе прямо написано, что франшизы нет
    elif unsure:
        notes.append("Не все данные о франшизе удалось подтвердить по тексту: укажите франшизу сами.")

    return {"terms": terms, "sum_cite": sum_cite, "risks_extra": risks_extra, "notes": notes, "dropped": dropped}


# ---------- вызов модели ----------

def _empty(error: str | None = None, note: str | None = None) -> dict[str, Any]:
    return {"terms": {}, "sum_cite": None, "risks_extra": [], "notes": [note] if note else [], "dropped": [], "draft": None,
            "tokens": 0, "error": error, "clauses_sent": []}


def read_policy_terms(
    doc: dict[str, Any],
    client: Any = None,
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.01,
    retries: int = 1,
    retry_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    prompt_path: str | pathlib.Path = PROMPT_PATH,
) -> dict[str, Any]:
    """Один вызов модели по полису. Никогда не бросает исключение из-за модели: тогда `error` и пустые `terms`."""
    clauses = select_clauses(doc)
    if not clauses:
        return _empty(note="В документе не нашли разделов про риски, страховую сумму и франшизу.")

    own_client = None
    try:
        if client is None:
            if not os.environ.get("GIGACHAT_CREDENTIALS"):
                return _empty(error="Не задана переменная окружения GIGACHAT_CREDENTIALS.")
            from gigachat import GigaChat

            own_client = GigaChat(timeout=120)
            client = own_client.__enter__()

        import extract  # тот же способ собрать запрос к GigaChat, что и для правил

        system_prompt = pathlib.Path(prompt_path).read_text(encoding="utf-8")
        request = extract._build_chat_request(model, temperature, system_prompt, build_user_message(clauses), terms_schema())
        draft = None
        tokens = 0
        last_error = ""
        for attempt in range(retries + 1):
            try:
                response = client.chat(request)
                usage = getattr(response, "usage", None)
                tokens += getattr(usage, "total_tokens", 0) or 0
                raw = response.choices[0].message.content
                if not isinstance(raw, str):
                    raise ValueError(f"Ожидалась JSON-строка, получено {type(raw).__name__}")
                draft = TermsDraft.model_validate_json(raw)
                break
            except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            if attempt < retries and retry_delay > 0:
                sleep_fn(retry_delay)
        if draft is None:
            result = _empty(error=last_error)
            result["tokens"] = tokens
            return result
    finally:
        if own_client is not None:
            own_client.__exit__(None, None, None)

    raw_draft = draft.model_dump(mode="json")  # что ответила модель до проверки: нужно, чтобы понять, почему что-то отброшено
    result = build_terms(draft, doc)
    result.update(tokens=tokens, error=None, clauses_sent=[str(c.get("clause_id")) for c in clauses], draft=raw_draft)
    return result


def with_extra_risks(result: dict[str, Any]) -> dict[str, Any]:
    """Условия так, как их увидит клиент на экране подтверждения: риски из всех пунктов вместе."""
    terms = dict(result["terms"])
    extra = {e for item in result.get("risks_extra") or [] for e in item["events"]}
    if extra and "selected_events" in terms:
        found = set(terms["selected_events"]) | extra
        terms["selected_events"] = [e.value for e in Event if e.value in found]
    return terms


def compare_with_gold(terms: dict[str, Any], gold: dict[str, Any]) -> dict[str, str]:
    """Сверка принятого с эталоном. «не найдено» и «неполно» допустимы (клиент отметит сам), «ОШИБКА» нет: принято неверное.

    Эталон: {"events": [...], "sum_insured_rub": число|null, "deductible": "none" | null |
    {"kind": "unconditional", "amount_rub": 30000} | {"kind": ..., "percent_of_sum": 1.5}}.
    """
    out: dict[str, str] = {}

    want_events = set(gold.get("events") or [])
    if "selected_events" not in terms:
        out["риски"] = "не найдено"
    elif set(terms["selected_events"]) == want_events:
        out["риски"] = "верно"
    elif set(terms["selected_events"]) < want_events:
        # Это не ошибка принятого, но клиент должен сам отметить недостающее: иначе «А если» скажет «риск не выбран».
        out["риски"] = f"неполно: не нашли {sorted(want_events - set(terms['selected_events']))}"
    else:
        out["риски"] = f"ОШИБКА: приняли {sorted(terms['selected_events'])}, в полисе {sorted(want_events)}"

    want_sum = gold.get("sum_insured_rub")
    if "sum_insured_rub" not in terms:
        out["сумма"] = "не найдено" if want_sum else "верно (в полисе её нет)"
    elif want_sum and abs(terms["sum_insured_rub"] - want_sum) < 0.005:
        out["сумма"] = "верно"
    else:
        out["сумма"] = f"ОШИБКА: приняли {terms['sum_insured_rub']}, в полисе {want_sum}"

    want_ded = gold.get("deductible")
    if "deductibles" not in terms:
        out["франшиза"] = "не найдено" if want_ded else "верно (в полисе её нет)"
    else:
        got = terms["deductibles"]
        if want_ded == "none":
            out["франшиза"] = "верно" if got == [] else f"ОШИБКА: приняли {got}, в полисе франшизы нет"
        elif isinstance(want_ded, dict) and len(got) == 1 and all(
            got[0].get(k) == v for k, v in want_ded.items()
        ):
            out["франшиза"] = "верно"
        else:
            out["франшиза"] = f"ОШИБКА: приняли {got}, в полисе {want_ded}"
    return out


def main(argv: list[str]) -> int:
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Что программа читает из полиса: риски, страховая сумма, франшиза")
    parser.add_argument("pdf_path", type=pathlib.Path, help="PDF полиса")
    parser.add_argument("--gold", type=pathlib.Path, help="JSON с эталоном: {имя_файла_без_pdf: {events, sum_insured_rub, deductible}}")
    parser.add_argument("--prompt", type=pathlib.Path, default=PROMPT_PATH, help="файл с промптом (по умолчанию prompt_terms.txt)")
    parser.add_argument("--raw", action="store_true", help="показать ответ модели до проверки кодом")
    args = parser.parse_args(argv[1:])
    import pipeline

    path = args.pdf_path
    if not path.is_file():
        print(f"PDF-файл не найден: {path}")
        return 1
    doc = pipeline.document_from_pdf(path, path.stem, "policy")
    result = read_policy_terms(doc, prompt_path=args.prompt)
    if result["error"]:
        print(f"Не получилось: {result['error']}")
        return 2
    print(f"Пунктов отправлено в модель: {len(result['clauses_sent'])} ({', '.join(result['clauses_sent'])}), токенов: {result['tokens']}")
    if args.raw:
        print("\nОтвет модели до проверки:")
        print(json.dumps(result.get("draft"), ensure_ascii=False, indent=2))
    print("\nПринято (это уйдёт в разбор):")
    print(json.dumps(result["terms"], ensure_ascii=False, indent=2))
    print("\nСтраховая сумма, где нашли:", json.dumps(result["sum_cite"], ensure_ascii=False))
    if result.get("risks_extra"):
        print("\nРиски из других пунктов (на экране будут отмечены тоже, с цитатой):")
        for item in result["risks_extra"]:
            print(f"  п. {item['clause_id']}: {', '.join(item['events'])}: {item['quote'][:120]}")
    print("\nОтброшено кодом (нет цитаты в тексте или число не из цитаты):")
    for item in result["dropped"]:
        print(f"  {item['what']}: {item['reason']}: {item['quote'][:120]}")
    print("\nЧто покажем клиенту подсказкой:")
    for note in result["notes"]:
        print("  -", note)
    if args.gold:
        gold = json.loads(args.gold.read_text(encoding="utf-8")).get(path.stem)
        if gold is None:
            print(f"\nВ {args.gold} нет эталона для «{path.stem}».")
        else:
            print("\nСверка с эталоном (ОШИБКА хуже, чем «не найдено»: принятое неверное попадёт клиенту):")
            for field, verdict in compare_with_gold(with_extra_risks(result), gold).items():
                print(f"  {field}: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

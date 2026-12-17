"""ОСАГО: «а если» по тексту закона 40-ФЗ.

Модуль отдельный от КАСКО: своя схема, свои факты и вердикты, общие с КАСКО файлы
(schema.py, prompt.txt, extract.py) не используются и не меняются.

Принципы те же, что в КАСКО:
- каждый вердикт опирается на цитату из закона (нет цитаты, нет утверждения);
- вердикт считает код, а не нейросеть;
- не хватает важного факта, значит «зависит» и список вопросов.

Правила лежат в data/osago/rules.json. Закон один для всех страховщиков, поэтому правила
собраны по тексту закона вручную, а цитаты проверяются по PDF: `python osago.py --check PDF`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import re
import sys
import unicodedata
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_PACK = ROOT / "data" / "osago" / "rules.json"

Verdict = Literal["covered", "partly", "not_covered", "recourse", "no_recourse", "depends", "no_data"]
Logic = Literal["limits", "ordered", "any_of"]

TONES: dict[str, str] = {
    "covered": "ok",
    "no_recourse": "ok",
    "partly": "warn",
    "depends": "warn",
    "recourse": "bad",
    "not_covered": "bad",
    "no_data": "info",
}
BADGES: dict[str, str] = {
    "covered": "Выплата положена",
    "partly": "Покроют только часть",
    "not_covered": "Не покрывается",
    "recourse": "Взыщут с вас",
    "no_recourse": "Взыскать не вправе",
    "depends": "Зависит от обстоятельств",
    "no_data": "Нужны данные",
}
MAX_RUB = 1e12


# --------------------------------------------------------------------------- модель


class Source(BaseModel):
    article: str = Field(min_length=1)  # «14», «11.1»
    point: str = Field(min_length=1)  # «п. 1 пп. «б»»
    quote: str = Field(min_length=10)
    page: Optional[int] = Field(default=None, ge=1)
    kind: str = "Основание"
    # если те же слова есть в статье дважды, «after» указывает фразу, после которой искать цитату
    after: Optional[str] = None


class Condition(BaseModel):
    fact: str
    equals: bool = True


class Note(BaseModel):
    text: str = Field(min_length=3)
    sources: list[Source] = Field(default_factory=list)


class Rule(BaseModel):
    id: str
    event: str
    when: list[Condition] = Field(default_factory=list)
    verdict: Optional[Verdict] = None
    badge: Optional[str] = None
    headline: str = Field(min_length=3)
    details: list[str] = Field(default_factory=list)
    scope: Optional[Literal["property", "health"]] = None
    limit_rub: Optional[int] = Field(default=None, gt=0)
    route: Optional[str] = None
    sources: list[Source] = Field(min_length=1)  # нет цитаты, нет правила
    notes: list[Note] = Field(default_factory=list)
    check_yourself: list[str] = Field(default_factory=list)

    @property
    def outcome_key(self) -> tuple[Any, ...]:
        return (self.verdict, self.limit_rub, self.route)


class EventCfg(BaseModel):
    id: str
    title: str
    description: str
    logic: Logic
    facts: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    headlines: dict[str, str] = Field(default_factory=dict)
    intro_sources: list[Source] = Field(default_factory=list)
    notes: list[Note] = Field(default_factory=list)
    check_yourself: list[str] = Field(default_factory=list)


class FactCfg(BaseModel):
    text: str = Field(min_length=5)


class Implication(BaseModel):
    if_fact: str
    if_equals: bool = True
    then_fact: str
    then_equals: bool = True


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    short: str
    edition: str
    file: str
    url: str


class Pack(BaseModel):
    schema_version: Literal["0.1"] = "0.1"
    product: Literal["osago"] = "osago"
    document: DocumentInfo
    facts: dict[str, FactCfg]
    implications: list[Implication] = Field(default_factory=list)
    events: list[EventCfg]
    rules: list[Rule]

    @model_validator(mode="after")
    def _check(self) -> "Pack":
        event_ids = [e.id for e in self.events]
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("Повторяющиеся id событий")
        rule_ids = [r.id for r in self.rules]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("Повторяющиеся id правил")
        known = set(self.facts)
        for e in self.events:
            for f in e.facts:
                if f not in known:
                    raise ValueError(f"Событие {e.id}: неизвестный факт {f}")
        for imp in self.implications:
            if imp.if_fact not in known or imp.then_fact not in known:
                raise ValueError(f"Следствие ссылается на неизвестный факт: {imp}")
        by_event = {e.id: e for e in self.events}
        for r in self.rules:
            ev = by_event.get(r.event)
            if ev is None:
                raise ValueError(f"Правило {r.id}: неизвестное событие {r.event}")
            for c in r.when:
                if c.fact not in known:
                    raise ValueError(f"Правило {r.id}: неизвестный факт {c.fact}")
                if c.fact not in ev.facts:
                    raise ValueError(f"Правило {r.id}: факт {c.fact} не входит в событие {r.event}")
            if ev.logic == "limits":
                if r.scope is None or r.limit_rub is None:
                    raise ValueError(f"Правило {r.id}: для лимитов нужны scope и limit_rub")
            else:
                if r.verdict is None:
                    raise ValueError(f"Правило {r.id}: не задан verdict")
            if ev.logic == "any_of" and len(r.when) != 1:
                raise ValueError(f"Правило {r.id}: в любом из условий ровно одно условие")
        return self

    def event(self, event_id: str) -> EventCfg:
        for e in self.events:
            if e.id == event_id:
                return e
        raise ValueError(f"Неизвестное событие ОСАГО: {event_id!r}")

    def rules_of(self, event_id: str) -> list[Rule]:
        return [r for r in self.rules if r.event == event_id]


_PACK_CACHE: dict[str, Pack] = {}


def load_pack(path: str | pathlib.Path | None = None) -> Pack:
    p = pathlib.Path(path) if path else DEFAULT_PACK
    key = str(p.resolve())
    if key not in _PACK_CACHE:
        _PACK_CACHE[key] = Pack.model_validate_json(p.read_text(encoding="utf-8"))
    return _PACK_CACHE[key]


# --------------------------------------------------------------------------- вычисление


def _clean(value: float) -> int | float:
    rounded = round(float(value), 2)
    return int(rounded) if rounded == int(rounded) else rounded


def rub(value: float) -> str:
    """Сумма с неразрывными пробелами, чтобы «400 000 ₽» не рвалось на две строки."""
    return f"{int(round(value)):,}".replace(",", "\u00a0") + "\u00a0₽"


def _check_amount(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: нужно число")
    if value != value or value < 0 or value > MAX_RUB:
        raise ValueError(f"{name}: число от 0 до {int(MAX_RUB)}")
    return float(value)


def _normalize_facts(pack: Pack, event: EventCfg, facts: dict[str, Any] | None) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for key, value in (facts or {}).items():
        if key not in pack.facts:
            raise ValueError(f"Неизвестный факт ОСАГО: {key!r}")
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ValueError(f"Факт {key}: нужно да или нет")
        result[key] = value
    # следствия: «у всех есть полис» значит «у виновного тоже есть», а «у виновного нет» значит «не у всех»
    for imp in pack.implications:
        if result.get(imp.if_fact) is imp.if_equals:
            current = result.get(imp.then_fact)
            if current is not None and current is not imp.then_equals:
                raise ValueError(
                    f"Ответы противоречат друг другу: {imp.if_fact} и {imp.then_fact}"
                )
            result[imp.then_fact] = imp.then_equals
        elif result.get(imp.then_fact) is (not imp.then_equals):
            result[imp.if_fact] = not imp.if_equals
    return {k: v for k, v in result.items() if k in event.facts}


def _basis(sources: list[Source], doc: DocumentInfo) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for s in sources:
        key = (s.article, s.point, s.quote)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "doc": doc.short,
            "article": s.article,
            "point": s.point,
            "page": s.page,
            "quote": s.quote,
            "kind": s.kind,
        })
    return out


def _notes(notes: list[Note], doc: DocumentInfo) -> list[dict[str, Any]]:
    return [{"text": n.text, "basis": _basis(n.sources, doc)} for n in notes]


def _questions(pack: Pack, fact_ids: list[str]) -> list[dict[str, str]]:
    seen: list[str] = []
    for f in fact_ids:
        if f not in seen:
            seen.append(f)
    return [{"fact": f, "text": pack.facts[f].text} for f in seen]


def _answered(pack: Pack, event: EventCfg, facts: dict[str, bool]) -> list[dict[str, Any]]:
    return [
        {"fact": f, "text": pack.facts[f].text, "value": facts[f]}
        for f in event.facts
        if f in facts
    ]


def _base_answer(pack: Pack, event: EventCfg, facts: dict[str, bool]) -> dict[str, Any]:
    return {
        "event": event.id,
        "title": event.title,
        "verdict": "no_data",
        "tone": "info",
        "badge": BADGES["no_data"],
        "headline": "",
        "details": [],
        "questions": [],
        "answered": _answered(pack, event, facts),
        "limits": [],
        "payout": None,
        "route": None,
        "limit_rub": None,
        "basis": [],
        "notes": _notes(event.notes, pack.document),
        "check_yourself": list(event.check_yourself),
        "document": pack.document.short,
    }


def _finish(answer: dict[str, Any], verdict: str, headline: str, badge: str | None = None) -> dict[str, Any]:
    answer["verdict"] = verdict
    answer["tone"] = TONES[verdict]
    answer["badge"] = badge or BADGES[verdict]
    answer["headline"] = headline
    return answer


def _evaluate_limits(
    pack: Pack,
    event: EventCfg,
    answer: dict[str, Any],
    property_loss: Optional[float],
    health_loss: Optional[float],
) -> dict[str, Any]:
    scopes = {r.scope: r for r in pack.rules_of(event.id)}
    titles = {"property": "Вред имуществу", "health": "Вред жизни и здоровью"}
    rows: list[dict[str, Any]] = []
    total_paid = 0.0
    total_over = 0.0
    used: list[Rule] = []
    for scope, loss in (("property", property_loss), ("health", health_loss)):
        rule = scopes[scope]
        row: dict[str, Any] = {
            "scope": scope,
            "title": titles[scope],
            "limit_rub": rule.limit_rub,
            "loss_rub": None,
            "paid_rub": None,
            "over_rub": None,
        }
        if loss is not None:
            paid = min(loss, float(rule.limit_rub))
            over = max(0.0, loss - float(rule.limit_rub))
            row.update(loss_rub=_clean(loss), paid_rub=_clean(paid), over_rub=_clean(over))
            total_paid += paid
            total_over += over
            used.append(rule)
        rows.append(row)
    answer["limits"] = rows

    if not used:
        sources = list(event.intro_sources) + [s for r in scopes.values() for s in r.sources]
        answer["basis"] = _basis(sources, pack.document)
        return _finish(
            answer,
            "no_data",
            "Укажите сумму ущерба, и мы покажем, сколько заплатит страховая. Пока видны только лимиты.",
        )

    sources = list(event.intro_sources) + [s for r in used for s in r.sources]
    answer["basis"] = _basis(sources, pack.document)
    answer["payout"] = {"paid_rub": _clean(total_paid), "over_rub": _clean(total_over)}
    for r in used:
        answer["check_yourself"].extend(c for c in r.check_yourself if c not in answer["check_yourself"])
    if total_over > 0:
        answer["details"].append(
            f"Сверх лимита остаётся {rub(total_over)}: по закону об ОСАГО страховая эту часть не платит."
        )
        return _finish(
            answer,
            "partly",
            f"Страховая заплатит до {rub(total_paid)}. Остальные {rub(total_over)} страховка не покроет.",
        )
    return _finish(
        answer,
        "covered",
        f"Страховая покроет весь указанный ущерб: {rub(total_paid)} укладываются в лимиты.",
    )


def _rule_status(rule: Rule, facts: dict[str, bool]) -> tuple[str, list[str]]:
    unknown: list[str] = []
    for cond in rule.when:
        value = facts.get(cond.fact)
        if value is None:
            unknown.append(cond.fact)
        elif value is not cond.equals:
            return "blocked", []
    return ("unknown", unknown) if unknown else ("fires", [])


def _apply_rule(pack: Pack, event: EventCfg, answer: dict[str, Any], rule: Rule) -> dict[str, Any]:
    answer["details"] = list(rule.details)
    answer["route"] = rule.route
    answer["limit_rub"] = rule.limit_rub
    answer["basis"] = _basis(list(event.intro_sources) + list(rule.sources), pack.document)
    answer["notes"] = _notes(list(rule.notes) + list(event.notes), pack.document)
    answer["check_yourself"] = list(rule.check_yourself) + [
        c for c in event.check_yourself if c not in rule.check_yourself
    ]
    return _finish(answer, str(rule.verdict), rule.headline, rule.badge)


def _evaluate_ordered(
    pack: Pack, event: EventCfg, answer: dict[str, Any], facts: dict[str, bool]
) -> dict[str, Any]:
    firing: Optional[Rule] = None
    pending: list[tuple[Rule, list[str]]] = []
    for rule in pack.rules_of(event.id):
        status, unknown = _rule_status(rule, facts)
        if status == "fires":
            firing = rule
            break
        if status == "unknown":
            pending.append((rule, unknown))

    if firing is not None and all(p.outcome_key == firing.outcome_key for p, _ in pending):
        return _apply_rule(pack, event, answer, firing)

    ask = [f for _, unknown in pending for f in unknown]
    if not ask:  # правила не покрывают набор ответов: так быть не должно, тест это проверяет
        answer["basis"] = _basis(list(event.intro_sources), pack.document)
        return _finish(answer, "no_data", "По этим ответам закон не даёт однозначного вывода.")
    answer["questions"] = _questions(pack, ask)
    answer["basis"] = _basis(list(event.intro_sources), pack.document)
    return _finish(
        answer,
        "depends",
        event.headlines.get("depends", "Ответьте на вопросы ниже, и вывод станет однозначным."),
    )


def _evaluate_any_of(
    pack: Pack,
    event: EventCfg,
    answer: dict[str, Any],
    facts: dict[str, bool],
    paid: Optional[float],
) -> dict[str, Any]:
    matched: list[Rule] = []
    unknown_facts: list[str] = []
    for rule in pack.rules_of(event.id):
        status, unknown = _rule_status(rule, facts)
        if status == "fires":
            matched.append(rule)
        elif status == "unknown":
            unknown_facts.extend(unknown)

    if matched:
        answer["details"] = [f"{r.headline}." for r in matched]
        sources = list(event.intro_sources) + [s for r in matched for s in r.sources]
        answer["basis"] = _basis(sources, pack.document)
        answer["check_yourself"] = list(event.check_yourself)
        headline = event.headlines["recourse"]
        if paid is not None:
            answer["payout"] = {"recourse_up_to_rub": _clean(paid)}
            headline += f" Потребовать могут до {rub(paid)}: в размере выплаты пострадавшему."
        return _finish(answer, "recourse", headline)

    if unknown_facts:
        answer["questions"] = _questions(pack, unknown_facts)
        answer["basis"] = _basis(list(event.intro_sources), pack.document)
        return _finish(answer, "depends", event.headlines["depends"])

    answer["basis"] = _basis(list(event.intro_sources), pack.document)
    return _finish(answer, "no_recourse", event.headlines["no_recourse"])


def evaluate(
    event: str,
    facts: dict[str, Any] | None = None,
    property_loss_rub: Any = None,
    health_loss_rub: Any = None,
    paid_rub: Any = None,
    pack: Pack | None = None,
) -> dict[str, Any]:
    """Главная точка входа: событие + известные факты (+ суммы) -> ответ с цитатами."""
    pack = pack or load_pack()
    cfg = pack.event(event)
    norm_facts = _normalize_facts(pack, cfg, facts)
    prop = _check_amount("property_loss_rub", property_loss_rub)
    health = _check_amount("health_loss_rub", health_loss_rub)
    paid = _check_amount("paid_rub", paid_rub)
    answer = _base_answer(pack, cfg, norm_facts)
    if cfg.logic == "limits":
        return _evaluate_limits(pack, cfg, answer, prop, health)
    if cfg.logic == "ordered":
        return _evaluate_ordered(pack, cfg, answer, norm_facts)
    return _evaluate_any_of(pack, cfg, answer, norm_facts, paid)


def describe(pack: Pack | None = None) -> dict[str, Any]:
    """Описание набора правил для страницы: события, вопросы, документ."""
    pack = pack or load_pack()
    events = []
    for e in pack.events:
        events.append({
            "id": e.id,
            "title": e.title,
            "description": e.description,
            "logic": e.logic,
            "inputs": e.inputs,
            "questions": [{"fact": f, "text": pack.facts[f].text} for f in e.facts],
        })
    return {
        "product": pack.product,
        "document": pack.document.model_dump(),
        "events": events,
        "rule_count": len(pack.rules),
    }


# --------------------------------------------------------------------------- проверка по PDF

_QUOTE_MARKS = str.maketrans({"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "‟": '"', "‑": "-", "–": "-", "—": "-"})
_PAGE_HEADER_RE = re.compile(
    r"Об обязательном страховании гражданской ответственности владельцев транспортных средств"
    r".{0,40}?Федеральный закон от 25\.04\.2002 N 40-ФЗ\s+Страница \d+\s+"
    r"Документ с изменениями и дополнениями \(новая редакция\)\s+ИС «Кодекс: 6 поколение» Интранет",
    re.S,
)


def normalize_quote(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = text.translate(_QUOTE_MARKS).replace("ё", "е").replace("Ё", "Е")
    return re.sub(r"\s+", " ", text).strip()


def read_pdf_pages(pdf_path: str | pathlib.Path) -> list[str]:
    import pymupdf  # нужен только для проверки цитат, сайту он не нужен

    with pymupdf.open(str(pdf_path)) as doc:
        return [page.get_text() for page in doc]


def _build_body(pages: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Склеивает страницы без колонтитулов; возвращает текст и (позиция начала страницы, номер)."""
    parts: list[str] = []
    starts: list[tuple[int, int]] = []
    pos = 0
    for number, text in enumerate(pages, 1):
        cleaned = _PAGE_HEADER_RE.sub(" ", text)
        norm = normalize_quote(cleaned)
        starts.append((pos, number))
        parts.append(norm)
        pos += len(norm) + 1
    return " ".join(parts), starts


def _page_at(starts: list[tuple[int, int]], pos: int) -> int:
    page = starts[0][1]
    for start, number in starts:
        if start <= pos:
            page = number
        else:
            break
    return page


def locate_quote(
    body: str,
    starts: list[tuple[int, int]],
    article: str,
    quote: str,
    after: Optional[str] = None,
) -> Optional[int]:
    """Номер страницы, где цитата стоит внутри нужной статьи; None, если цитаты нет."""
    needle = normalize_quote(quote)
    positions = [m.start() for m in re.finditer(re.escape(needle), body)]
    if not positions:
        return None
    key = article.replace(".", "_")
    head_re = re.compile(rf"Статья {re.escape(key)}\. ")
    next_head_re = re.compile(r"Статья \d+(?:_\d+)?\. ")
    heads = [m.start() for m in head_re.finditer(body)]
    for pos in positions:
        left = [h for h in heads if h <= pos]
        if not left:
            continue
        h = left[-1]
        nxt = next_head_re.search(body, h + 8)
        end = nxt.start() if nxt else len(body)
        # цитата должна стоять внутри нужной статьи: до заголовка следующей
        if pos >= end:
            continue
        if after and body.find(normalize_quote(after), h, pos) == -1:
            continue
        return _page_at(starts, pos)
    return None


def iter_sources(pack: Pack):
    for e in pack.events:
        for s in e.intro_sources:
            yield f"событие {e.id}", s
        for n in e.notes:
            for s in n.sources:
                yield f"событие {e.id}, заметка", s
    for r in pack.rules:
        for s in r.sources:
            yield f"правило {r.id}", s
        for n in r.notes:
            for s in n.sources:
                yield f"правило {r.id}, заметка", s


def check_quotes(
    pack: Pack, pdf_path: str | pathlib.Path
) -> tuple[list[str], list[tuple[Source, int]]]:
    """Проверяет каждую цитату по PDF. Возвращает (проблемы, найденные страницы)."""
    pages = read_pdf_pages(pdf_path)
    body, starts = _build_body(pages)
    problems: list[str] = []
    found: list[tuple[Source, int]] = []
    for where, src in iter_sources(pack):
        page = locate_quote(body, starts, src.article, src.quote, src.after)
        if page is None:
            problems.append(f"{where}: цитаты нет в статье {src.article}: «{src.quote[:70]}…»")
            continue
        if src.page is not None and src.page != page:
            problems.append(f"{where}: страница в правилах {src.page}, в PDF {page} (ст. {src.article})")
        found.append((src, page))
    return problems, found


def write_pages(pack_path: str | pathlib.Path, pdf_path: str | pathlib.Path) -> int:
    """Проставляет номера страниц у всех цитат в rules.json. Возвращает число цитат."""
    path = pathlib.Path(pack_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    pages = read_pdf_pages(pdf_path)
    body, starts = _build_body(pages)
    count = 0

    def fix(src: dict[str, Any]) -> None:
        nonlocal count
        page = locate_quote(body, starts, src["article"], src["quote"], src.get("after"))
        if page is None:
            raise SystemExit(f"Цитаты нет в PDF (ст. {src['article']}): {src['quote'][:80]}")
        src["page"] = page
        count += 1

    def walk(container: dict[str, Any]) -> None:
        for s in container.get("intro_sources", []) + container.get("sources", []):
            fix(s)
        for n in container.get("notes", []):
            for s in n.get("sources", []):
                fix(s)

    for e in data["events"]:
        walk(e)
    for r in data["rules"]:
        walk(r)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return count


# --------------------------------------------------------------------------- полнота правил


def all_fact_assignments(pack: Pack, event_id: str):
    """Все полные наборы ответов события, не противоречащие следствиям (для проверки полноты)."""
    event = pack.event(event_id)
    for values in itertools.product([True, False], repeat=len(event.facts)):
        facts = dict(zip(event.facts, values))
        try:
            _normalize_facts(pack, event, facts)
        except ValueError:
            continue
        yield facts


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ОСАГО: проверка правил и быстрый пример")
    parser.add_argument("--check", metavar="PDF", help="проверить все цитаты по PDF закона")
    parser.add_argument("--write-pages", metavar="PDF", help="проставить страницы в rules.json по PDF")
    parser.add_argument("--rules", default=str(DEFAULT_PACK))
    args = parser.parse_args(argv)

    if args.write_pages:
        n = write_pages(args.rules, args.write_pages)
        print(f"Страницы проставлены у {n} цитат.")
        return 0
    pack = load_pack(args.rules)
    if args.check:
        problems, found = check_quotes(pack, args.check)
        for p in problems:
            print("ПРОБЛЕМА:", p)
        print(f"Цитат проверено: {len(found) + len(problems)}, найдено: {len(found)}, проблем: {len(problems)}")
        return 1 if problems else 0
    print(json.dumps(describe(pack), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main())

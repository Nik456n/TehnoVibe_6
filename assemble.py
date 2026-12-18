"""Детерминированная сборка канонической модели полиса (`PolicyModel`) без нейросети.

Принимает пункты документов от парсера (№1) и черновики правил от LLM (№2),
проставляет метаданные источников, проверяет дословность цитат, привязывает
оговорки `carve_back` к исключениям, разрешает явные `overrides` и переносит
параметры полиса. Всё неоднозначное или неразборное попадает в `unresolved`.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from typing import Any, Literal

from pydantic import ValidationError

from schema import Condition, Deductible, Event, OTHER_TOPICS, OtherNote, PolicyModel, Rule, Source

_DOC_ROLE_ORDER = {"rules": 0, "policy": 1, "addendum": 2}

# Прямые слова о замене. Простая ссылка («согласно п. 4.1») заменой не считается.
_REPLACEMENT_RE = re.compile(
    r"\bв изменение\b|\bв отмену\b|\bвместо (п\.|пункт|положени)|\bзаменя(ет|ют)(ся)?\b|\bзамен[её]н[аы]?\b",
    re.IGNORECASE,
)
_ADDITION_RE = re.compile(r"\bв дополнение\b|\bи дополнение\b|\bдополнительно\b", re.IGNORECASE)


def _is_explicit_replacement(clause: dict[str, Any]) -> bool:
    text = normalize_text(str(clause.get("text") or ""))
    return bool(_REPLACEMENT_RE.search(text)) and not _ADDITION_RE.search(text)


def normalize_text(text: str) -> str:
    """Единая нормализация для проверки цитат: пробелы, переносы, мягкие дефисы."""
    return " ".join(unicodedata.normalize("NFKC", text).replace("\u00ad", "").split())


def _is_quote_in_clause(quote: str, clause: dict[str, Any]) -> bool:
    norm_quote = normalize_text(quote)
    if not norm_quote:
        return False
    text = str(clause.get("text") or "")
    if norm_quote in normalize_text(text):
        return True
    title = str(clause.get("title") or "")
    if title:
        return norm_quote in normalize_text(f"{title} {text}")
    return False


# --- Починка цитат ---------------------------------------------------------------------
# Нейросеть часто почти точно копирует фрагмент: добавляет двоеточие или кавычку по краям,
# теряет перенос строки. Такую цитату программа заменяет на ТОЧНЫЙ текст из пункта и помечает
# `quote_repaired`. Если похожего фрагмента нет, цитата остаётся неподтверждённой
# (`quote_verified=False`), и правило в ответе сопровождается просьбой проверить оригинал.

_EDGE_JUNK = " \t\r\n:;,.-\u2013\u2014\u00ab\u00bb\"'\u201c\u201d\u201e()[]"
_MIN_REPAIR_RATIO = 0.90
_MIN_FUZZY_QUOTE_LEN = 20
_MAX_FUZZY_WORDS = 4000
# Слова, от которых зависит смысл: если их число в цитате и в найденном фрагменте разное,
# фрагмент не подставляем (это уже другая мысль, а не опечатка).
_MEANING_WORDS = frozenset({"не", "ни", "нет", "без", "кроме", "исключением", "исключая", "только"})


def _meaning_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in re.findall(r"[\w\-]+", text.casefold()):
        if token in _MEANING_WORDS:
            counts[token] = counts.get(token, 0) + 1
    return counts


def _find_similar_fragment(quote: str, haystack: str, min_ratio: float = _MIN_REPAIR_RATIO) -> str | None:
    """Ищет в тексте фрагмент, похожий на цитату не меньше чем на `min_ratio`.

    Перебирает окна из слов длиной примерно как цитата и берёт самое похожее.
    Возвращает дословный фрагмент текста или `None`.
    """
    quote_words = quote.split()
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", haystack)]
    if not quote_words or not spans or len(spans) > _MAX_FUZZY_WORDS:
        return None

    matcher = difflib.SequenceMatcher(None, autojunk=False)
    matcher.set_seq2(quote.casefold())
    best_ratio, best_fragment = min_ratio, None
    n = len(quote_words)
    for size in range(max(1, n - 2), n + 3):
        for start in range(0, len(spans) - size + 1):
            fragment = haystack[spans[start][0]: spans[start + size - 1][1]]
            matcher.set_seq1(fragment.casefold())
            if matcher.real_quick_ratio() < best_ratio or matcher.quick_ratio() < best_ratio:
                continue
            ratio = matcher.ratio()
            if ratio >= best_ratio:
                best_ratio, best_fragment = ratio, fragment

    if best_fragment is None or _meaning_counts(best_fragment) != _meaning_counts(quote):
        return None
    return best_fragment


def _verify_or_repair_quote(quote: str, clause: dict[str, Any]) -> tuple[str, bool, bool]:
    """Возвращает `(цитата, подтверждена_дословно, поправлена)`.

    1. Цитата уже дословно есть в пункте: ничего не меняем.
    2. Лишнее по краям (двоеточие, кавычка, скобка): срезаем.
    3. Почти совпадает с фрагментом пункта (>= 90%): подставляем фрагмент как есть.
    4. Иначе цитата остаётся как была и считается неподтверждённой.
    """
    quote = quote.strip()
    if _is_quote_in_clause(quote, clause):
        return quote, True, False

    trimmed = quote.strip(_EDGE_JUNK)
    if trimmed != quote and len(trimmed) >= 10 and _is_quote_in_clause(trimmed, clause):
        return trimmed, True, True

    candidate = normalize_text(trimmed)
    if len(candidate) >= _MIN_FUZZY_QUOTE_LEN:
        text = normalize_text(str(clause.get("text") or ""))
        title = normalize_text(str(clause.get("title") or ""))
        haystacks = [text] + ([f"{title} {text}"] if title else [])
        for haystack in haystacks:
            fragment = _find_similar_fragment(candidate, haystack)
            if fragment is not None and len(fragment) >= 10:
                return fragment, True, True
    return quote, False, False


def _make_unresolved(
    kind: str,
    reason: str,
    details: str,
    *,
    doc_id: str | None = None,
    clause_id: str | None = None,
    page: int | None = None,
    draft: Any = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "reason": reason,
        "doc_id": doc_id,
        "clause_id": clause_id,
        "page": page,
        "details": details,
        "draft": draft,
    }


def _extract_clause_drafts(
    raw_drafts: Any,
    clauses: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Приводит черновики правил к списку пар `(clause_id, draft_dict)`.

    Поддерживает:
    - dict `{clause_id: {"rules": [...]}}` или `{clause_id: [...]}` (формат probe_gigachat.py);
    - list записей `{"clause_id": ..., "rules": [...]}` или плоских черновиков с `clause_id`;
    - черновики, вложенные в `clause["rules"]` / `clause["drafts"]`, если `raw_drafts` не задан.
    """
    pairs: list[tuple[str, dict[str, Any]]] = []

    if isinstance(raw_drafts, dict):
        for clause_id, payload in raw_drafts.items():
            rules_list = payload.get("rules") if isinstance(payload, dict) else payload
            if not isinstance(rules_list, list):
                pairs.append((str(clause_id), {"_invalid_payload": payload}))
                continue
            for item in rules_list:
                pairs.append((str(clause_id), item if isinstance(item, dict) else {"_invalid_item": item}))
        return pairs

    if isinstance(raw_drafts, list):
        for entry in raw_drafts:
            if not isinstance(entry, dict):
                pairs.append(("", {"_invalid_item": entry}))
                continue
            cid = str(entry.get("clause_id") or "")
            if "rules" in entry and isinstance(entry["rules"], list):
                for item in entry["rules"]:
                    pairs.append((cid, item if isinstance(item, dict) else {"_invalid_item": item}))
            else:
                pairs.append((cid, entry))
        return pairs

    if raw_drafts is None:
        for clause in clauses:
            cid = str(clause.get("clause_id") or "")
            embedded = clause.get("rules") if "rules" in clause else clause.get("drafts")
            if isinstance(embedded, list):
                for item in embedded:
                    pairs.append((cid, item if isinstance(item, dict) else {"_invalid_item": item}))
    return pairs


def _build_source_from_clause(
    doc_id: str,
    doc_role: Literal["policy", "addendum", "rules"],
    clause: dict[str, Any],
    quote: str,
) -> Source:
    """Создаёт `Source`, строго беря `clause_id` и `page` от парсера №1."""
    return Source(
        doc_id=doc_id,
        doc_role=doc_role,
        clause_id=str(clause["clause_id"]),
        page=int(clause["page"]),
        quote=quote.strip(),
    )


def _keep_unknown_condition(
    draft: dict[str, Any],
    quote: str,
    doc_id: str,
    clause: dict[str, Any],
    unresolved: list[dict[str, Any]],
) -> dict[str, Any]:
    """Запрет или оговорка без единого условия сработали бы всегда. Считаем условие нераспознанным."""
    if draft.get("kind") not in ("exclusion", "carve_back"):
        return draft
    if draft.get("when") or str(draft.get("unparsed_condition") or "").strip():
        return draft
    unresolved.append(_make_unresolved(
        "rule", "empty_condition",
        f"В пункте {clause['clause_id']} у запрета или оговорки не заполнено условие.",
        doc_id=doc_id, clause_id=str(clause["clause_id"]), page=clause.get("page"), draft=draft,
    ))
    return {**draft, "unparsed_condition": quote}


def _validate_rule_payload(
    draft: dict[str, Any],
    rule_id: str,
    source: Source,
    quote_verified: bool,
    *,
    cancels: str | None = None,
    quote_repaired: bool = False,
) -> Rule:
    events = [Event(e) for e in draft["events"]]
    when = [Condition.model_validate(c) for c in draft.get("when", [])]
    return Rule(
        rule_id=rule_id,
        kind=draft["kind"],
        events=events,
        when=when,
        unparsed_condition=draft.get("unparsed_condition"),
        cancels=cancels,
        overrides=None,
        source=source,
        quote_verified=quote_verified,
        quote_repaired=quote_repaired,
    )


def _next_rule_id(doc_id: str, clause_id: str, used_ids: set[str]) -> str:
    idx = 1
    while True:
        candidate = f"{doc_id}:{clause_id}:{idx}"
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate
        idx += 1


def _find_single_exclusion(
    clause_id: str,
    exclusions_by_clause: dict[str, list[Rule]],
) -> tuple[Rule | None, list[Rule]]:
    candidates = exclusions_by_clause.get(clause_id, [])
    if len(candidates) == 1:
        return candidates[0], candidates
    return None, candidates


def _resolve_carve_back_target(
    clause: dict[str, Any],
    exclusions_by_clause: dict[str, list[Rule]],
    rejected_clauses: set[str],
) -> tuple[Rule | None, str | None, list[Rule]]:
    """Ищет единственное исключение в том же пункте или в родительском пункте."""
    cid = str(clause["clause_id"])
    if cid in rejected_clauses:
        return None, "carve_back_target_rejected", []
    target, candidates = _find_single_exclusion(cid, exclusions_by_clause)
    if len(candidates) == 1:
        return target, None, candidates
    if len(candidates) > 1:
        return None, "ambiguous_carve_back_target", candidates

    parent_id = clause.get("parent_id")
    if parent_id is not None:
        if str(parent_id) in rejected_clauses:
            return None, "carve_back_target_rejected", []
        target, parent_candidates = _find_single_exclusion(str(parent_id), exclusions_by_clause)
        if len(parent_candidates) == 1:
            return target, None, parent_candidates
        if len(parent_candidates) > 1:
            return None, "ambiguous_carve_back_target", parent_candidates

    return None, "carve_back_target_not_found", []


def _resolve_source_for_term(
    clause_id: str | None,
    quote: str | None,
    raw_source: Any,
    preferred_clauses: list[tuple[str, Literal["policy", "addendum", "rules"], dict[str, Any]]],
    unresolved: list[dict[str, Any]],
    term_kind: str,
) -> Source | None:
    """Разрешает `Source` для выбранных рисков или франшизы через пункты от №1."""
    cid = clause_id
    q = quote
    if isinstance(raw_source, dict):
        cid = cid or raw_source.get("clause_id")
        q = q if q is not None else raw_source.get("quote")

    if not cid:
        unresolved.append(_make_unresolved(
            term_kind,
            "missing_clause_id",
            f"Не указан номер пункта для {term_kind}.",
            draft=raw_source or quote,
        ))
        return None

    matches = [(d_id, d_role, cl) for d_id, d_role, cl in preferred_clauses if str(cl.get("clause_id")) == str(cid)]
    if len(matches) != 1:
        reason = "clause_not_found" if not matches else "ambiguous_clause_id"
        unresolved.append(_make_unresolved(
            term_kind,
            reason,
            f"Пункт {cid!r} для {term_kind} не найден однозначно среди документов полиса.",
            clause_id=str(cid),
        ))
        return None

    doc_id, doc_role, clause = matches[0]
    quote_str = str(q or "").strip()
    if len(quote_str) < 10:
        unresolved.append(_make_unresolved(
            term_kind,
            "invalid_quote",
            f"Цитата для {term_kind} в пункте {cid} короче 10 символов или отсутствует.",
            doc_id=doc_id,
            clause_id=str(cid),
            page=clause.get("page"),
            draft=q,
        ))
        return None

    try:
        source = _build_source_from_clause(doc_id, doc_role, clause, quote_str)
    except (ValidationError, KeyError, TypeError, ValueError) as exc:
        unresolved.append(_make_unresolved(
            term_kind,
            "invalid_source",
            f"Некорректный источник для {term_kind}: {exc}",
            doc_id=doc_id,
            clause_id=str(cid),
            draft=raw_source,
        ))
        return None

    if not _is_quote_in_clause(quote_str, clause):
        unresolved.append(_make_unresolved(
            term_kind,
            "quote_not_verified",
            f"Цитата для {term_kind} в пункте {cid} не найдена дословно в тексте пункта.",
            doc_id=doc_id,
            clause_id=str(cid),
            page=source.page,
            draft=quote_str,
        ))
        return None

    return source


def _merge_policy_terms(
    documents: list[dict[str, Any]],
    explicit_terms: dict[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for doc in documents:
        if doc.get("doc_role") in ("policy", "addendum"):
            doc_terms = doc.get("policy_terms") or doc.get("terms")
            if isinstance(doc_terms, dict):
                merged.update(doc_terms)
    if explicit_terms:
        merged.update(explicit_terms)
    return merged


def _build_other_note(
    draft: dict[str, Any],
    clause: dict[str, Any],
    doc_id: str,
    doc_role: Literal["policy", "addendum", "rules"],
    used_note_ids: set[str],
    unresolved: list[dict[str, Any]],
) -> OtherNote | None:
    """Пункт вне покрытия и запретов: записываем отдельно, в правила полиса не кладём."""
    cid = str(clause["clause_id"])
    quote, quote_verified, quote_repaired = _verify_or_repair_quote(str(draft.get("quote") or ""), clause)
    topic = str(draft.get("topic") or "").strip() or None
    if topic is not None and topic not in OTHER_TOPICS:
        topic = None  # тема вне списка: пункт всё равно «прочее», просто без темы
    events = [Event(e) for e in draft.get("events") or [] if str(e) in {ev.value for ev in Event}]
    try:
        source = _build_source_from_clause(doc_id, doc_role, clause, quote)
        idx = 1
        while f"{doc_id}:{cid}:other:{idx}" in used_note_ids:
            idx += 1
        note_id = f"{doc_id}:{cid}:other:{idx}"
        used_note_ids.add(note_id)
        return OtherNote(
            note_id=note_id, topic=topic, events=events, source=source,
            quote_verified=quote_verified, quote_repaired=quote_repaired,
        )
    except (ValidationError, KeyError, TypeError, ValueError) as exc:
        unresolved.append(_make_unresolved(
            "other",
            "invalid_other_note",
            f"Запись «прочее» в пункте {cid} не прошла проверку: {exc}",
            doc_id=doc_id, clause_id=cid, page=clause.get("page"), draft=draft,
        ))
        return None


# ---- Область продукта: КАСКО. Исключения других рисков и «шапки» списков правилами не считаем ----

_CASCO_RISK_WORDS = ("ущерб", "хищен", "угон", "каско", "гибел", "тотал")
_OTHER_RISK_WORDS = (
    "гражданск", "ответственност", "несчастн", "gap", "гэп", "техническ", "помощ",
    "жизн", "здоров", "юридическ", "дсаго",
)
_RISK_PHRASE_RE = re.compile(r"\b(?:по|в\s+рамках)\s+риск(?:у|ам|а|ов)\b([^.:;]{0,200})", re.IGNORECASE)
_QUOTED_NAME_RE = re.compile(r"[«\"“„]([^«»\"“”„]{2,80})[»\"”“]")
_NUMERIC_CLAUSE_RE = re.compile(r"\d+(?:\.\d+)+")


def _own_risk_scope(text: Any) -> bool | None:
    """Про какие риски сказано в начале пункта: True — есть риск КАСКО, False — только другие, None — не сказано."""
    head = " ".join(str(text or "").split())[:300]
    match = _RISK_PHRASE_RE.search(head)
    if match is None:
        return None
    names = [name.lower() for name in _QUOTED_NAME_RE.findall(match.group(1))]
    if not names:
        return None
    # «Гражданская ответственность за ущерб третьим лицам» — это другой риск, хотя слово «ущерб» в названии есть
    other = [any(word in name for word in _OTHER_RISK_WORDS) for name in names]
    casco = [not is_other and any(word in name for word in _CASCO_RISK_WORDS) for name, is_other in zip(names, other)]
    if any(casco):
        return True
    if all(other):
        return False
    return None


def _clause_ancestors(clause_id: str, parent_of: dict[str, str | None], known_ids: set[str]) -> list[str]:
    """Родители пункта от ближнего к дальнему. Для номеров вида 4.7.1 иерархию задаёт сам номер."""
    if _NUMERIC_CLAUSE_RE.fullmatch(clause_id):
        parts = clause_id.split(".")
        return [prefix for i in range(len(parts) - 1, 0, -1) if (prefix := ".".join(parts[:i])) in known_ids]
    chain: list[str] = []
    seen = {clause_id}
    current = parent_of.get(clause_id)
    while current and current not in seen:
        if current not in known_ids:
            break  # parent_id указывает на пункт, которого нет в документе: цепочка на этом кончается
        chain.append(current)
        seen.add(current)
        current = parent_of.get(current)
    return chain


def _hierarchy(clauses: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    by_id = {str(c["clause_id"]): c for c in clauses}
    parent_of = {
        cid: (str(c["parent_id"]) if c.get("parent_id") not in (None, "") else None) for cid, c in by_id.items()
    }
    known = set(by_id)
    return by_id, {cid: _clause_ancestors(cid, parent_of, known) for cid in by_id}


def _out_of_scope_clause_ids(by_id: dict[str, dict[str, Any]], ancestors: dict[str, list[str]]) -> set[str]:
    """Пункты, которые относятся только к рискам вне КАСКО (гражданская ответственность, несчастный случай, GAP)."""
    own = {cid: _own_risk_scope(clause.get("text")) for cid, clause in by_id.items()}
    out: set[str] = set()
    for cid in by_id:
        state = own[cid]
        if state is None:
            state = next((own[a] for a in ancestors.get(cid, []) if own.get(a) is not None), None)
        if state is False:
            out.add(cid)
    return out


def _stem_header_ids(
    by_id: dict[str, dict[str, Any]],
    ancestors: dict[str, list[str]],
    exclusion_clause_ids: set[str],
) -> set[str]:
    """Пункты-«шапки» списка («…не являются страховыми случаями:»), у которых исключения вынесены в подпункты."""
    headers: set[str] = set()
    for cid in exclusion_clause_ids:
        for ancestor in ancestors.get(cid, []):
            if str(by_id.get(ancestor, {}).get("text") or "").rstrip().endswith(":"):
                headers.add(ancestor)
    return headers


def assemble(
    documents: list[dict[str, Any]],
    *,
    policy_terms: dict[str, Any] | None = None,
    insurer: str | None = None,
    synthetic: bool | None = None,
) -> dict[str, Any]:
    """Собирает `PolicyModel` и список `unresolved` из результатов парсера и LLM-черновиков.

    Черновики вида `other` (франшиза, срок договора, возврат премии, обязанности) в правила не
    попадают: они возвращаются отдельным списком `other_notes`. Цитаты, которые нейросеть
    скопировала почти точно, чинятся (`quote_repaired`), остальные остаются неподтверждёнными.

    Параметры:
    - `documents`: список словарей документов `{doc_id, doc_role, clauses, rule_drafts?}`.
    - `policy_terms`: параметры полиса (`selected_events`, `sum_insured_rub`,
      `sum_is_aggregate`, `deductibles`, `insurer`, `synthetic`).
    """
    ordered_docs = sorted(
        documents,
        key=lambda d: _DOC_ROLE_ORDER.get(str(d.get("doc_role")), 99),
    )

    unresolved: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []  # не вошло в модель сознательно: вне КАСКО или «шапка» списка
    all_rules: list[Rule] = []
    other_notes: list[OtherNote] = []
    used_rule_ids: set[str] = set()
    used_note_ids: set[str] = set()
    rules_doc_by_clause: dict[str, list[Rule]] = {}
    policy_clause_index: list[tuple[str, Literal["policy", "addendum", "rules"], dict[str, Any]]] = []

    for doc in ordered_docs:
        doc_id = str(doc["doc_id"])
        doc_role: Literal["policy", "addendum", "rules"] = doc["doc_role"]
        clauses = list(doc.get("clauses") or [])
        clauses_by_id: dict[str, dict[str, Any]] = {}
        counts = Counter(str(clause["clause_id"]) for clause in clauses)
        for clause in clauses:
            cid = str(clause["clause_id"])
            if counts[cid] == 1:
                clauses_by_id[cid] = clause
            if doc_role in ("policy", "addendum"):
                policy_clause_index.append((doc_id, doc_role, clause))
        for cid, count in counts.items():
            if count > 1:
                unresolved.append(_make_unresolved(
                    "clause", "duplicate_clause_id",
                    f"Номер пункта {cid!r} встречается в документе {count} раза.",
                    doc_id=doc_id, clause_id=cid,
                ))

        raw_drafts = doc["rule_drafts"] if "rule_drafts" in doc else doc.get("drafts")
        draft_pairs = _extract_clause_drafts(raw_drafts, clauses)

        doc_exclusions_by_clause: dict[str, list[Rule]] = {}
        doc_rules_by_clause: dict[str, list[Rule]] = {}
        pending_carve_backs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        rejected_clauses: set[str] = set()

        scope_out: set[str] = set()
        stem_headers: set[str] = set()
        if doc_role == "rules":
            by_id, ancestors = _hierarchy(clauses)
            scope_out = _out_of_scope_clause_ids(by_id, ancestors)
            stem_headers = _stem_header_ids(by_id, ancestors, {
                cid for cid, d in draft_pairs
                if cid not in scope_out and isinstance(d, dict) and d.get("kind") == "exclusion"
            })

        # 1. Сначала собираем coverage и exclusion, чтобы carve_back мог привязаться независимо от порядка.
        for cid, draft in draft_pairs:
            if cid in scope_out:
                skipped.append({
                    "doc_id": doc_id, "clause_id": cid, "reason": "out_of_scope_risk",
                    "kind": draft.get("kind") if isinstance(draft, dict) else None,
                })
                continue
            clause = clauses_by_id.get(cid)
            if clause is None:
                unresolved.append(_make_unresolved(
                    "rule",
                    "clause_not_found",
                    f"Пункт {cid!r} не найден в документе {doc_id}.",
                    doc_id=doc_id,
                    clause_id=cid or None,
                    draft=draft,
                ))
                continue

            if not isinstance(draft, dict) or "_invalid_payload" in draft or "_invalid_item" in draft:
                rejected_clauses.add(cid)
                unresolved.append(_make_unresolved(
                    "rule",
                    "invalid_rule_draft",
                    f"Некорректный формат черновика в пункте {cid}.",
                    doc_id=doc_id,
                    clause_id=cid,
                    page=clause.get("page"),
                    draft=draft,
                ))
                continue

            kind = draft.get("kind")
            if kind == "carve_back":
                pending_carve_backs.append((clause, draft))
                continue
            if kind == "other":
                note = _build_other_note(draft, clause, doc_id, doc_role, used_note_ids, unresolved)
                if note is not None:
                    other_notes.append(note)
                continue

            quote, quote_verified, quote_repaired = _verify_or_repair_quote(str(draft.get("quote") or ""), clause)
            draft = _keep_unknown_condition(draft, quote, doc_id, clause, unresolved)
            try:
                source = _build_source_from_clause(doc_id, doc_role, clause, quote)
                rule_id = _next_rule_id(doc_id, cid, used_rule_ids)
                rule = _validate_rule_payload(
                    draft, rule_id, source, quote_verified, quote_repaired=quote_repaired,
                )
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                unresolved.append(_make_unresolved(
                    "rule",
                    "invalid_rule_draft",
                    f"Черновик правила в пункте {cid} не прошёл проверку схемы: {exc}",
                    doc_id=doc_id,
                    clause_id=cid,
                    page=clause.get("page"),
                    draft=draft,
                ))
                rejected_clauses.add(cid)
                continue

            all_rules.append(rule)
            doc_rules_by_clause.setdefault(cid, []).append(rule)
            if rule.kind == "exclusion":
                doc_exclusions_by_clause.setdefault(cid, []).append(rule)
            if doc_role == "rules":
                rules_doc_by_clause.setdefault(cid, []).append(rule)

        # 2. Привязываем оговорки carve_back к исключению в том же или родительском пункте.
        for clause, draft in pending_carve_backs:
            cid = str(clause["clause_id"])
            target_ex, err_reason, candidates = _resolve_carve_back_target(
                clause, doc_exclusions_by_clause, rejected_clauses
            )
            events = draft.get("events")
            if target_ex is not None and isinstance(events, list):
                if not {str(e) for e in events} & {e.value for e in target_ex.events}:
                    target_ex, err_reason = None, "carve_back_events_mismatch"
            if target_ex is None:
                unresolved.append(_make_unresolved(
                    "carve_back",
                    err_reason or "carve_back_target_not_found",
                    f"Не удалось однозначно привязать оговорку в пункте {cid}: найдено кандидатов {len(candidates)}.",
                    doc_id=doc_id,
                    clause_id=cid,
                    page=clause.get("page"),
                    draft={
                        "draft": draft,
                        "candidate_rule_ids": [c.rule_id for c in candidates],
                    },
                ))
                continue

            quote, quote_verified, quote_repaired = _verify_or_repair_quote(str(draft.get("quote") or ""), clause)
            draft = _keep_unknown_condition(draft, quote, doc_id, clause, unresolved)
            try:
                source = _build_source_from_clause(doc_id, doc_role, clause, quote)
                rule_id = _next_rule_id(doc_id, cid, used_rule_ids)
                rule = _validate_rule_payload(
                    draft,
                    rule_id,
                    source,
                    quote_verified,
                    cancels=target_ex.rule_id,
                    quote_repaired=quote_repaired,
                )
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                unresolved.append(_make_unresolved(
                    "carve_back",
                    "invalid_rule_draft",
                    f"Черновик оговорки в пункте {cid} не прошёл проверку схемы: {exc}",
                    doc_id=doc_id,
                    clause_id=cid,
                    page=clause.get("page"),
                    draft=draft,
                ))
                continue

            all_rules.append(rule)
            doc_rules_by_clause.setdefault(cid, []).append(rule)
            if doc_role == "rules":
                rules_doc_by_clause.setdefault(cid, []).append(rule)

        # 2а. «Шапку» списка, исключения которой вынесены в подпункты, в правила не берём:
        # её содержание уже есть в подпунктах. Если к шапке привязана оговорка, оставляем.
        if stem_headers:
            cancelled = {r.cancels for r in all_rules if r.cancels}
            for header_id in sorted(stem_headers):
                for rule in list(doc_exclusions_by_clause.get(header_id, [])):
                    if rule.rule_id in cancelled:
                        continue
                    all_rules.remove(rule)
                    doc_exclusions_by_clause[header_id].remove(rule)
                    doc_rules_by_clause[header_id].remove(rule)
                    if rule in rules_doc_by_clause.get(header_id, []):
                        rules_doc_by_clause[header_id].remove(rule)
                    skipped.append({
                        "doc_id": doc_id, "clause_id": header_id, "reason": "stem_header",
                        "kind": "exclusion", "rule_id": rule.rule_id,
                    })

        # 3. Замена пунктов правил пунктами полиса/допсоглашения только по явной ссылке.
        if doc_role in ("policy", "addendum"):
            for cid, clause in clauses_by_id.items():
                refs = [str(r) for r in (clause.get("refs") or []) if r is not None]
                if not refs:
                    continue

                policy_clause_rules = doc_rules_by_clause.get(cid, [])
                target_rules: list[Rule] = []
                for ref in refs:
                    target_rules.extend(rules_doc_by_clause.get(ref, []))

                if not _is_explicit_replacement(clause):
                    if policy_clause_rules and target_rules:
                        unresolved.append(_make_unresolved(
                            "override", "reference_without_replacement_wording",
                            f"Пункт {cid} ссылается на {refs}, но о замене прямо не говорит.",
                            doc_id=doc_id, clause_id=cid, page=clause.get("page"),
                        ))
                    continue

                if (len(refs) == 1 and len(policy_clause_rules) == 1 and len(target_rules) == 1
                        and policy_clause_rules[0].kind == target_rules[0].kind):
                    policy_clause_rules[0].overrides = target_rules[0].rule_id
                else:
                    if not target_rules:
                        reason = "override_target_not_found"
                    elif not policy_clause_rules:
                        reason = "override_without_policy_rule"
                    else:
                        reason = "ambiguous_override"
                    unresolved.append(_make_unresolved(
                        "override",
                        reason,
                        (
                            f"Не удалось однозначно выполнить замену для пункта {cid} по ссылкам {refs}: "
                            f"правил в пункте полиса={len(policy_clause_rules)}, целей в правилах={len(target_rules)}."
                        ),
                        doc_id=doc_id,
                        clause_id=cid,
                        page=clause.get("page"),
                        draft={
                            "refs": refs,
                            "policy_rule_ids": [r.rule_id for r in policy_clause_rules],
                            "target_rule_ids": [r.rule_id for r in target_rules],
                        },
                    ))

    # 4. Переносим выбранные риски, страховую сумму и франшизы.
    terms = _merge_policy_terms(ordered_docs, policy_terms)
    resolved_insurer = insurer if insurer is not None else str(terms.get("insurer") or "Не указан")
    resolved_synthetic = synthetic if synthetic is not None else bool(terms.get("synthetic", False))

    selected_events: list[Event] | None = None
    selected_events_source: Source | None = None
    if terms.get("selected_events") is not None:
        try:
            parsed_events = [Event(e) for e in terms["selected_events"]]
            if not parsed_events:
                raise ValueError("список пуст, считаем, что риски не найдены")
            source = _resolve_source_for_term(
                terms.get("selected_events_clause_id"),
                terms.get("selected_events_quote"),
                terms.get("selected_events_source"),
                policy_clause_index,
                unresolved,
                "selected_events",
            )
            if source is not None:
                selected_events = parsed_events
                selected_events_source = source
        except (TypeError, ValueError) as exc:
            unresolved.append(_make_unresolved(
                "selected_events",
                "invalid_selected_events",
                f"Некорректный список выбранных рисков: {exc}",
                draft=terms.get("selected_events"),
            ))

    sum_insured_rub: float | None = None
    if terms.get("sum_insured_rub") is not None:
        raw_sum = terms["sum_insured_rub"]
        if isinstance(raw_sum, bool) or not isinstance(raw_sum, (int, float)) or raw_sum <= 0:
            unresolved.append(_make_unresolved(
                "sum_insured",
                "invalid_sum_insured",
                f"Страховая сумма должна быть положительным числом, получено {raw_sum!r}.",
                draft=raw_sum,
            ))
        else:
            sum_insured_rub = float(raw_sum)

    sum_is_aggregate: bool | None = None
    if terms.get("sum_is_aggregate") is not None:
        raw_agg = terms["sum_is_aggregate"]
        if not isinstance(raw_agg, bool):
            unresolved.append(_make_unresolved(
                "sum_insured",
                "invalid_sum_is_aggregate",
                f"sum_is_aggregate должен быть bool, получено {raw_agg!r}.",
                draft=raw_agg,
            ))
        else:
            sum_is_aggregate = raw_agg

    deductibles: list[Deductible] = []
    raw_deductibles = terms.get("deductibles") or []
    if not isinstance(raw_deductibles, list):
        unresolved.append(_make_unresolved(
            "deductible", "invalid_deductible", "deductibles должен быть списком.", draft=raw_deductibles,
        ))
        raw_deductibles = []
    for raw_ded in raw_deductibles:
        if not isinstance(raw_ded, dict):
            unresolved.append(_make_unresolved(
                "deductible",
                "invalid_deductible",
                "Черновик франшизы должен быть словарём.",
                draft=raw_ded,
            ))
            continue

        source = _resolve_source_for_term(
            raw_ded.get("clause_id"),
            raw_ded.get("quote"),
            raw_ded.get("source"),
            policy_clause_index,
            unresolved,
            "deductible",
        )
        if source is None:
            continue

        try:
            ded = Deductible(
                kind=raw_ded["kind"],
                amount_rub=raw_ded.get("amount_rub"),
                percent_of_sum=raw_ded.get("percent_of_sum"),
                events=[Event(e) for e in raw_ded["events"]],
                source=source,
            )
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            unresolved.append(_make_unresolved(
                "deductible",
                "invalid_deductible",
                f"Черновик франшизы не прошёл проверку схемы: {exc}",
                doc_id=source.doc_id,
                clause_id=source.clause_id,
                page=source.page,
                draft=raw_ded,
            ))
            continue

        deductibles.append(ded)

    # Нет списка франшиз или разобраны не все: выплату считать нельзя (неизвестно ≠ нет).
    payout_blocked = (
        not isinstance(terms.get("deductibles"), list) or len(deductibles) != len(raw_deductibles)
    )

    policy_model = PolicyModel(
        insurer=resolved_insurer,
        synthetic=resolved_synthetic,
        selected_events=selected_events,
        selected_events_source=selected_events_source,
        sum_insured_rub=sum_insured_rub,
        sum_is_aggregate=sum_is_aggregate,
        deductibles=deductibles,
        payout_blocked=payout_blocked,
        rules=all_rules,
    )
    return {
        "policy": policy_model,
        "unresolved": unresolved,
        "other_notes": other_notes,
        "skipped": skipped,
    }

"""Детерминированная сборка канонической модели полиса (`PolicyModel`) без нейросети.

Принимает пункты документов от парсера (№1) и черновики правил от LLM (№2),
проставляет метаданные источников, проверяет дословность цитат, привязывает
оговорки `carve_back` к исключениям, разрешает явные `overrides` и переносит
параметры полиса. Всё неоднозначное или неразборное попадает в `unresolved`.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Literal

from pydantic import ValidationError

from schema import Condition, Deductible, Event, PolicyModel, Rule, Source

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


def assemble(
    documents: list[dict[str, Any]],
    *,
    policy_terms: dict[str, Any] | None = None,
    insurer: str | None = None,
    synthetic: bool | None = None,
) -> dict[str, Any]:
    """Собирает `PolicyModel` и список `unresolved` из результатов парсера и LLM-черновиков.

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
    all_rules: list[Rule] = []
    used_rule_ids: set[str] = set()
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

        # 1. Сначала собираем coverage и exclusion, чтобы carve_back мог привязаться независимо от порядка.
        for cid, draft in draft_pairs:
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

            quote = str(draft.get("quote") or "").strip()
            draft = _keep_unknown_condition(draft, quote, doc_id, clause, unresolved)
            try:
                source = _build_source_from_clause(doc_id, doc_role, clause, quote)
                rule_id = _next_rule_id(doc_id, cid, used_rule_ids)
                quote_verified = _is_quote_in_clause(quote, clause)
                rule = _validate_rule_payload(draft, rule_id, source, quote_verified)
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

            quote = str(draft.get("quote") or "").strip()
            draft = _keep_unknown_condition(draft, quote, doc_id, clause, unresolved)
            try:
                source = _build_source_from_clause(doc_id, doc_role, clause, quote)
                rule_id = _next_rule_id(doc_id, cid, used_rule_ids)
                quote_verified = _is_quote_in_clause(quote, clause)
                rule = _validate_rule_payload(
                    draft,
                    rule_id,
                    source,
                    quote_verified,
                    cancels=target_ex.rule_id,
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
    }

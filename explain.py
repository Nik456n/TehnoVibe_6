"""Генератор объяснения условий полиса простыми словами (без нейросети).

Строит шаблонные фразы строго по карточкам `PolicyModel`. Каждая фраза о документе
сопровождается цитатой и номером пункта; отсутствующие данные помечаются как
«в полисе не нашли».
"""
from __future__ import annotations

from typing import Any

from presentation import USER_CLAUSE_ID, clause_reference
from schema import (
    ASSUMED_FACTS,
    ASSUMED_FACTS_OUTSIDE_ROAD_ACCIDENT,
    Condition,
    Deductible,
    Event,
    Fact,
    PolicyModel,
    Rule,
    Source,
)


def _where(source: Source) -> str:
    """Где в документе: «п. 4.1». Для данных, которые клиент указал сам, пункта нет."""
    return "по вашим данным" if source.clause_id == USER_CLAUSE_ID else f"п. {source.clause_id}"


EVENT_LABELS: dict[Event, str] = {
    Event.ROAD_ACCIDENT: "ДТП",
    Event.THEFT: "Хищение или угон",
    Event.NATURAL: "Стихийное явление",
    Event.THIRD_PARTY: "Действия третьих лиц",
    Event.FIRE: "Пожар",
}

_CONDITION_PHRASES: dict[tuple[Fact, bool], str] = {
    (Fact.DRIVER_LISTED, True): "водитель допущен по полису",
    (Fact.DRIVER_LISTED, False): "автомобилем управлял водитель, не допущенный по полису",
    (Fact.DRIVER_INTOXICATED, True): "водитель находился в состоянии опьянения",
    (Fact.DRIVER_INTOXICATED, False): "водитель был трезв",
    (Fact.DRIVER_HAS_LICENSE, True): "у водителя были действующие права нужной категории",
    (Fact.DRIVER_HAS_LICENSE, False): "у водителя не было действующих прав нужной категории",
    (Fact.KEYS_OR_DOCS_LEFT_IN_CAR, True): "ключи или документы оставались в автомобиле",
    (Fact.KEYS_OR_DOCS_LEFT_IN_CAR, False): "ключи и документы не оставались в автомобиле",
    (Fact.KEYS_TAKEN_BY_ROBBERY, True): "ключи или документы были отняты путём грабежа или разбоя",
    (Fact.KEYS_TAKEN_BY_ROBBERY, False): "ключи или документы не были отняты путём грабежа или разбоя",
    (Fact.AUTHORITY_CERTIFICATE, True): "есть документ компетентного органа",
    (Fact.AUTHORITY_CERTIFICATE, False): "нет документа компетентного органа",
    (Fact.USED_AS_TAXI, True): "автомобиль использовался как такси",
    (Fact.USED_AS_TAXI, False): "автомобиль не использовался как такси",
    (Fact.INTENTIONAL_DAMAGE, True): "ущерб причинён умышленно страхователем или выгодоприобретателем",
    (Fact.INTENTIONAL_DAMAGE, False): "умышленного причинения ущерба не было",
}

_ASSUMED_NOTES: dict[Fact, str] = {
    Fact.INTENTIONAL_DAMAGE: "умысла страхователя не было",
    Fact.DRIVER_INTOXICATED: "водитель не находился в опьянении",
    Fact.DRIVER_LISTED: "водитель был допущен к управлению по полису",
    Fact.DRIVER_HAS_LICENSE: "у водителя были действующие права",
}


def _format_money(amount: float) -> str:
    rounded = round(amount, 2)
    if rounded.is_integer():
        return f"{int(rounded):,}".replace(",", " ") + " ₽"
    return f"{rounded:,.2f}".replace(",", " ") + " ₽"


def _source_citation(source: Source, *, rule_id: str | None = None) -> dict[str, Any]:
    return {
        "doc_id": source.doc_id,
        "doc_role": source.doc_role,
        "clause_id": source.clause_id,
        "page": source.page,
        "quote": source.quote,
        "rule_id": rule_id,
    }


def _make_phrase(
    text: str,
    *,
    found: bool,
    source: Source | None = None,
    rule_id: str | None = None,
) -> dict[str, Any]:
    citations = [_source_citation(source, rule_id=rule_id)] if source is not None else []
    return {
        "found": found,
        "text": text,
        "rule_id": rule_id,
        "clause_id": source.clause_id if source is not None else None,
        "page": source.page if source is not None else None,
        "quote": source.quote if source is not None else None,
        "citations": citations,
    }


def _condition_text(cond: Condition) -> str:
    return _CONDITION_PHRASES.get(
        (cond.fact, cond.equals),
        f"{cond.fact.value} = {'да' if cond.equals else 'нет'}",
    )


def _format_rule_conditions(rule: Rule) -> str:
    parts = [_condition_text(c) for c in rule.when]
    if rule.unparsed_condition:
        ref = clause_reference(rule.unparsed_condition)
        parts.append(f"условия покрытия описаны в п. {ref} правил" if ref
                     else f"условие из текста: «{rule.unparsed_condition}»")
    return " и ".join(parts)


def _active_rules_for_event(model: PolicyModel, event: Event) -> list[Rule]:
    overridden_ids = {
        r.overrides for r in model.rules if r.overrides is not None and event in r.events
    }
    return [
        r for r in model.rules
        if event in r.events and r.rule_id not in overridden_ids
    ]


def _explain_selected_events(model: PolicyModel) -> dict[str, Any]:
    if model.selected_events is None or model.selected_events_source is None:
        return {
            "found": False,
            "events": [],
            "text": "Выбранные риски: в полисе не нашли.",
            "citations": [],
        }

    labels = ", ".join(EVENT_LABELS[e] for e in model.selected_events)
    src = model.selected_events_source
    return {
        "found": True,
        "events": [e.value for e in model.selected_events],
        "text": f"Выбранные риски: {labels} ({_where(src)}).",
        "citations": [_source_citation(src)],
    }


def _explain_sum_insured(model: PolicyModel) -> dict[str, Any]:
    if model.sum_insured_rub is None:
        return {
            "found": False,
            "amount_rub": None,
            "is_aggregate": model.sum_is_aggregate,
            "text": "Страховая сумма: в полисе не нашли.",
            "citations": [],
        }

    amount_str = _format_money(model.sum_insured_rub)
    suffix = ""
    if model.sum_is_aggregate is True:
        suffix = " (агрегатная — уменьшается после каждой выплаты)"
    elif model.sum_is_aggregate is False:
        suffix = " (неагрегатная — не уменьшается после выплаты)"
    return {
        "found": True,
        "amount_rub": model.sum_insured_rub,
        "is_aggregate": model.sum_is_aggregate,
        "text": f"Страховая сумма: {amount_str}{suffix}.",
        "citations": [],
    }


def _deductible_phrase(deductible: Deductible) -> dict[str, Any]:
    if deductible.amount_rub is not None:
        val = _format_money(deductible.amount_rub)
    else:
        pct = deductible.percent_of_sum or 0
        pct_str = str(int(pct)) if float(pct).is_integer() else str(pct)
        val = f"{pct_str}% от страховой суммы"

    events_str = ", ".join(EVENT_LABELS[e] for e in deductible.events)
    src = deductible.source
    if deductible.kind == "unconditional":
        text = (
            f"Безусловная франшиза {val} по рискам ({events_str}): "
            f"эту сумму вычитают из каждой выплаты ({_where(src)})."
        )
    else:
        text = (
            f"Условная франшиза {val} по рискам ({events_str}): "
            f"убыток до {val} не возмещается, при большем убытке выплата полная ({_where(src)})."
        )
    return {
        "found": True,
        "kind": deductible.kind,
        "events": [e.value for e in deductible.events],
        "text": text,
        "clause_id": src.clause_id,
        "page": src.page,
        "quote": src.quote,
        "citations": [_source_citation(src)],
    }


def _explain_deductibles(model: PolicyModel) -> list[dict[str, Any]]:
    if model.deductibles:
        return [_deductible_phrase(d) for d in model.deductibles]

    text = (
        "Франшиза: в полисе не нашли (или условия франшизы разобраны не полностью)."
        if model.payout_blocked
        else "Франшиза: в полисе не нашли."
    )
    return [{
        "found": False,
        "kind": None,
        "events": [],
        "text": text,
        "clause_id": None,
        "page": None,
        "quote": None,
        "citations": [],
    }]


def _explain_event(model: PolicyModel, event: Event) -> dict[str, Any]:
    title = EVENT_LABELS[event]
    selected: bool | None = (
        None if model.selected_events is None else (event in model.selected_events)
    )
    active_rules = _active_rules_for_event(model, event)
    by_id = {r.rule_id: r for r in active_rules}

    when_covered: list[dict[str, Any]] = []
    when_not_covered: list[dict[str, Any]] = []
    carve_backs: list[dict[str, Any]] = []
    check_yourself: list[dict[str, Any]] = []

    if selected is False and model.selected_events_source is not None:
        src = model.selected_events_source
        when_not_covered.append(_make_phrase(
            f"Риск «{title}» не выбран в полисе ({_where(src)}).",
            found=True,
            source=src,
        ))
        return {
            "event": event.value,
            "title": title,
            "selected": False,
            "summary": f"Риск «{title}» не застрахован по полису ({_where(src)}).",
            "when_covered": [],
            "when_not_covered": when_not_covered,
            "carve_backs": [],
            "check_yourself": [],
        }

    coverages = [r for r in active_rules if r.kind == "coverage"]
    exclusions = [r for r in active_rules if r.kind == "exclusion"]
    cbacks = [r for r in active_rules if r.kind == "carve_back"]

    if not coverages:
        when_covered.append(_make_phrase(
            f"Условия покрытия для события «{title}» в карточках не нашли.",
            found=False,
        ))
    else:
        for cov in coverages:
            cond = _format_rule_conditions(cov)
            ref = None if cov.when else clause_reference(cov.unparsed_condition)
            if ref:  # в листе полиса условие только отсылает к пункту правил
                text = (f"Риск «{title}» назван в полисе (п. {cov.source.clause_id}); "
                        f"условия покрытия там описаны в п. {ref} правил.")
            elif cond:
                text = f"Заплатят при наступлении события «{title}», если {cond} (п. {cov.source.clause_id})."
            else:
                text = f"Заплатят при наступлении события «{title}» (п. {cov.source.clause_id})."
            when_covered.append(_make_phrase(text, found=True, source=cov.source, rule_id=cov.rule_id))

    for ex in exclusions:
        cond = _format_rule_conditions(ex)
        text = (
            f"Не заплатят, если {cond} (п. {ex.source.clause_id})."
            if cond
            else f"Установлено исключение по событию «{title}» (п. {ex.source.clause_id})."
        )
        when_not_covered.append(_make_phrase(text, found=True, source=ex.source, rule_id=ex.rule_id))

    for cb in cbacks:
        cond = _format_rule_conditions(cb)
        target_ex = by_id.get(cb.cancels) if cb.cancels else None
        target_ref = f"п. {target_ex.source.clause_id}" if target_ex is not None else "запрет"
        text = (
            f"Оговорка «за исключением» отменяет запрет ({target_ref}), если {cond} (п. {cb.source.clause_id})."
            if cond
            else f"Оговорка «за исключением» к запрету ({target_ref}) (п. {cb.source.clause_id})."
        )
        carve_backs.append(_make_phrase(text, found=True, source=cb.source, rule_id=cb.rule_id))

    defaults_for_event = dict(ASSUMED_FACTS)
    if event != Event.ROAD_ACCIDENT:
        defaults_for_event.update(ASSUMED_FACTS_OUTSIDE_ROAD_ACCIDENT)

    seen_checks: set[tuple[str, str]] = set()
    known_clauses = {r.source.clause_id for r in model.rules}
    for rule in active_rules:
        if rule.unparsed_condition:
            key = ("unparsed", rule.rule_id)
            if key not in seen_checks:
                seen_checks.add(key)
                ref = clause_reference(rule.unparsed_condition)
                # ссылка на пункт этого же документа: его условия учтены, проверять нечего
                if ref is None or ref not in known_clauses:
                    if ref:
                        text = (f"Условия покрытия указаны в п. {ref} правил (ссылка в {_where(rule.source)}). "
                                "Такого пункта в загруженном файле нет: загрузите PDF вместе с правилами, "
                                "и мы разберём условия.")
                    else:
                        text = (f"Условие из {_where(rule.source)}: «{rule.unparsed_condition}». "
                                "Мы не смогли проверить его сами; если сомневаетесь, откройте этот пункт.")
                    check_yourself.append(_make_phrase(text, found=True, source=rule.source, rule_id=rule.rule_id))
        if not rule.quote_verified:
            key = ("unverified", rule.rule_id)
            if key not in seen_checks:
                seen_checks.add(key)
                check_yourself.append(_make_phrase(
                    f"Если сомневаетесь, сверьтесь с оригиналом (п. {rule.source.clause_id}): цитата не подтверждена дословно.",
                    found=True,
                    source=rule.source,
                    rule_id=rule.rule_id,
                ))
        for cond in rule.when:
            if cond.fact in defaults_for_event and cond.equals != defaults_for_event[cond.fact]:
                key = ("assumed", f"{rule.rule_id}:{cond.fact.value}")
                if key not in seen_checks:
                    seen_checks.add(key)
                    note = _ASSUMED_NOTES.get(cond.fact, cond.fact.value)
                    check_yourself.append(_make_phrase(
                        f"По умолчанию предполагается, что {note} — при ином обстоятельстве действуют ограничения (п. {rule.source.clause_id}).",
                        found=True,
                        source=rule.source,
                        rule_id=rule.rule_id,
                    ))

    if selected is None:
        summary = f"Риск «{title}»: в полисе не нашли, выбран ли этот риск."
    elif coverages:
        summary = f"Риск «{title}» застрахован (п. {coverages[0].source.clause_id}); исключений: {len(exclusions)}."
    else:
        summary = f"Риск «{title}» отмечен в полисе, но карточка покрытия в правилах не найдена."

    return {
        "event": event.value,
        "title": title,
        "selected": selected,
        "summary": summary,
        "when_covered": when_covered,
        "when_not_covered": when_not_covered,
        "carve_backs": carve_backs,
        "check_yourself": check_yourself,
    }


def explain(model: PolicyModel) -> dict[str, Any]:
    """Формирует структурированное объяснение условий полиса простыми словами."""
    return {
        "insurer": model.insurer,
        "synthetic": model.synthetic,
        "selected_events": _explain_selected_events(model),
        "sum_insured": _explain_sum_insured(model),
        "deductibles": _explain_deductibles(model),
        "events": {ev.value: _explain_event(model, ev) for ev in Event},
    }

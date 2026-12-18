"""Поиск «дыр» (ограничений и пробелов покрытия) в полисе КАСКО без нейросети."""
from __future__ import annotations

from typing import Any, Sequence

from schema import Event, Fact, PolicyModel, Rule, Source

_EVENT_TITLES: dict[Event, str] = {
    Event.ROAD_ACCIDENT: "ДТП",
    Event.THEFT: "Хищение или угон",
    Event.NATURAL: "Стихийное явление",
    Event.THIRD_PARTY: "Действия третьих лиц",
    Event.FIRE: "Пожар",
}


def _source_citation(source: Source, *, rule_id: str | None = None) -> dict[str, Any]:
    return {
        "doc_id": source.doc_id,
        "doc_role": source.doc_role,
        "clause_id": source.clause_id,
        "page": source.page,
        "quote": source.quote,
        "rule_id": rule_id,
    }


def _dedup_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for item in citations:
        key = (item.get("doc_id"), item.get("clause_id"), item.get("page"), item.get("quote"))
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _active_rules_for_event(model: PolicyModel, event: Event) -> list[Rule]:
    overridden_ids = {
        r.overrides for r in model.rules if r.overrides is not None and event in r.events
    }
    return [
        r for r in model.rules
        if event in r.events and r.rule_id not in overridden_ids
    ]


def _has_condition(rule: Rule, fact: Fact, equals: bool) -> bool:
    return any(c.fact == fact and c.equals is equals for c in rule.when)


def _carve_back_signature(rule: Rule) -> tuple[frozenset[tuple[str, bool]], str | None]:
    when_sig = frozenset((c.fact.value, c.equals) for c in rule.when)
    unparsed_sig = " ".join((rule.unparsed_condition or "").lower().split()) or None
    return when_sig, unparsed_sig


def _describe_carve_back(rule: Rule) -> str:
    if rule.unparsed_condition:
        return rule.unparsed_condition
    parts = [f"{c.fact.value}={'да' if c.equals else 'нет'}" for c in rule.when]
    return ", ".join(parts) if parts else rule.source.quote


def _make_item(
    item_id: str,
    title: str,
    status: str,
    citations: list[dict[str, Any]] | None = None,
    market: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "title": title,
        "status": status,
        "citations": _dedup_citations(citations or []),
        "market": market or [],
    }


def find_gaps(
    model: PolicyModel,
    market_models: Sequence[PolicyModel] = (),
) -> list[dict[str, Any]]:
    """Ищет «дыры» в полисе клиента и сравнивает оговорки с моделями других страховщиков."""
    items: list[dict[str, Any]] = []

    # 1. Пять проверок risk_<событие>
    for ev in Event:
        ev_label = _EVENT_TITLES[ev]
        item_id = f"risk_{ev.value}"
        if model.selected_events is None:
            items.append(_make_item(
                item_id,
                f"Риск «{ev_label}»: в полисе не нашли список рисков",
                "no_data",
            ))
        elif ev in model.selected_events:
            cits = [_source_citation(model.selected_events_source)] if model.selected_events_source else []
            items.append(_make_item(item_id, f"Риск «{ev_label}» выбран в полисе", "ok", cits))
        else:
            cits = [_source_citation(model.selected_events_source)] if model.selected_events_source else []
            items.append(_make_item(item_id, f"Риск «{ev_label}» не выбран в полисе", "gap", cits))

    # 2. Франшиза
    if model.deductibles:
        cits = [_source_citation(d.source) for d in model.deductibles]
        items.append(_make_item(
            "deductible",
            f"Есть франшиза ({len(model.deductibles)} шт.): часть убытка оплачивает клиент",
            "gap",
            cits,
        ))
    else:
        items.append(_make_item(
            "deductible",
            "Франшиза в полисе не найдена",
            "no_data",
        ))

    # Остальные проверки — только по выбранным рискам (если список неизвестен, по всем).
    scope_events = set(model.selected_events) if model.selected_events is not None else set(Event)
    active_by_event = {ev: _active_rules_for_event(model, ev) for ev in scope_events}

    # 3. keys_robbery
    key_exclusions: list[tuple[Event, Rule]] = []
    for ev, rules in active_by_event.items():
        for rule in rules:
            if rule.kind == "exclusion" and _has_condition(rule, Fact.KEYS_OR_DOCS_LEFT_IN_CAR, True):
                key_exclusions.append((ev, rule))

    # То же ограничение бывает записано как условие покрытия («страховой случай — кража, если ключей
    # и документов в машине нет», так у СОГАЗ). Оговорки о грабеже при такой записи нет, поэтому это «дыра».
    key_coverages: list[Rule] = []
    for rules in active_by_event.values():
        for rule in rules:
            if rule.kind == "coverage" and _has_condition(rule, Fact.KEYS_OR_DOCS_LEFT_IN_CAR, False):
                key_coverages.append(rule)

    if not key_exclusions and key_coverages:
        items.append(_make_item(
            "keys_robbery",
            "Кража или угон покрываются, только если ключи и документы не оставлены в машине",
            "gap",
            [_source_citation(cov.source, rule_id=cov.rule_id) for cov in key_coverages],
        ))
    elif not key_exclusions:
        items.append(_make_item(
            "keys_robbery",
            "Запрет из-за оставленных ключей или документов не найден",
            "no_data",
        ))
    else:
        robbery_cbs: list[Rule] = []
        missing_robbery = False
        for ev, ex in key_exclusions:
            matching_cbs = [
                r for r in active_by_event[ev]
                if r.kind == "carve_back"
                and r.cancels == ex.rule_id
                and _has_condition(r, Fact.KEYS_TAKEN_BY_ROBBERY, True)
            ]
            if matching_cbs:
                robbery_cbs.extend(matching_cbs)
            else:
                missing_robbery = True

        cits = [_source_citation(ex.source, rule_id=ex.rule_id) for _, ex in key_exclusions]
        cits.extend(_source_citation(cb.source, rule_id=cb.rule_id) for cb in robbery_cbs)
        if missing_robbery:
            items.append(_make_item(
                "keys_robbery",
                "Отказ при оставленных ключах/документах без оговорки о грабеже или разбое",
                "gap",
                cits,
            ))
        else:
            items.append(_make_item(
                "keys_robbery",
                "При отказе из-за ключей в машине есть оговорка про грабёж или разбой",
                "ok",
                cits,
            ))

    # 4. certificate
    active_coverages: list[Rule] = []
    cert_dependent_rules: list[Rule] = []
    for rules in active_by_event.values():
        for rule in rules:
            if rule.kind == "coverage":
                active_coverages.append(rule)
                if _has_condition(rule, Fact.AUTHORITY_CERTIFICATE, True):
                    cert_dependent_rules.append(rule)
            elif rule.kind == "exclusion" and _has_condition(rule, Fact.AUTHORITY_CERTIFICATE, False):
                cert_dependent_rules.append(rule)

    if cert_dependent_rules:
        items.append(_make_item(
            "certificate",
            "Выплата зависит от справки компетентных органов",
            "gap",
            [_source_citation(r.source, rule_id=r.rule_id) for r in cert_dependent_rules],
        ))
    elif active_coverages:
        items.append(_make_item(
            "certificate",
            "Обязательное требование справки в карточках не выявлено",
            "ok",
            [_source_citation(r.source, rule_id=r.rule_id) for r in active_coverages],
        ))
    else:
        items.append(_make_item(
            "certificate",
            "Карточек покрытия для проверки требования справки не найдено",
            "no_data",
        ))

    # 5. unlisted_driver
    unlisted_exclusions = [
        rule
        for rules in active_by_event.values()
        for rule in rules
        if rule.kind == "exclusion" and _has_condition(rule, Fact.DRIVER_LISTED, False)
    ]
    if unlisted_exclusions:
        items.append(_make_item(
            "unlisted_driver",
            "Есть отказ при управлении водителем, не допущенным по полису",
            "gap",
            [_source_citation(r.source, rule_id=r.rule_id) for r in unlisted_exclusions],
        ))
    else:
        items.append(_make_item(
            "unlisted_driver",
            "Запрет для не указанного в полисе водителя не найден",
            "no_data",
        ))

    # 6. Сравнение оговорок carve_back с правилами других страховщиков (market_models)
    if market_models:
        client_cbs_by_event = {
            ev: {_carve_back_signature(r) for r in rules if r.kind == "carve_back"}
            for ev, rules in active_by_event.items()
        }
        missing_market: dict[tuple[Event, tuple[frozenset[tuple[str, bool]], str | None]], tuple[Rule, list[dict[str, Any]]]] = {}

        for m_model in market_models:
            for ev in scope_events:
                m_rules = _active_rules_for_event(m_model, ev)
                for m_cb in m_rules:
                    if m_cb.kind != "carve_back":
                        continue
                    sig = _carve_back_signature(m_cb)
                    if sig in client_cbs_by_event.get(ev, set()):
                        continue
                    key = (ev, sig)
                    market_entry = {
                        "insurer": m_model.insurer,
                        "rule_id": m_cb.rule_id,
                        "event": ev.value,
                        "doc_id": m_cb.source.doc_id,
                        "doc_role": m_cb.source.doc_role,
                        "clause_id": m_cb.source.clause_id,
                        "page": m_cb.source.page,
                        "quote": m_cb.source.quote,
                    }
                    if key not in missing_market:
                        missing_market[key] = (m_cb, [market_entry])
                    else:
                        missing_market[key][1].append(market_entry)

        for idx, ((ev, _), (sample_cb, m_entries)) in enumerate(missing_market.items(), start=1):
            desc = _describe_carve_back(sample_cb)
            items.append(_make_item(
                f"market_{ev.value}_{idx}",
                f"У них есть, у вас не нашли ({_EVENT_TITLES[ev]}): {desc}",
                "gap",
                citations=[],
                market=m_entries,
            ))

    return items

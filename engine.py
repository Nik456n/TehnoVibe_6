"""Детерминированный движок оценки сценариев «а если…» для полисов КАСКО.

Работает строго без нейросети поверх канонической модели `PolicyModel` из `schema.py`.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from clauses import clause_reference
from schema import (
    ASSUMED_FACTS,
    ASSUMED_FACTS_OUTSIDE_ROAD_ACCIDENT,
    Deductible,
    Event,
    Fact,
    PolicyModel,
    Rule,
    Source,
    Verdict,
)

_RuleEvalStatus = Literal["true", "false", "unknown", "unverifiable"]


def _normalize_event(event: str | Event) -> Event:
    return event if isinstance(event, Event) else Event(event)


def _normalize_facts(facts: dict[str, bool] | None) -> dict[str, bool]:
    if not facts:
        return {}
    normalized: dict[str, bool] = {}
    for key, value in facts.items():
        fact_key = key.value if isinstance(key, Enum) else str(key)
        if fact_key not in {f.value for f in Fact}:
            raise ValueError(f"неизвестное обстоятельство: {fact_key}")
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ValueError(f"{fact_key}: нужно True, False или None, а не {value!r}")
        normalized[fact_key] = value
    return normalized


def _normalize_confirmed(model: PolicyModel, confirmed: dict[str, bool] | None) -> dict[str, bool]:
    if not confirmed:
        return {}
    known = {r.rule_id for r in model.rules}
    normalized: dict[str, bool] = {}
    for rule_id, value in confirmed.items():
        if rule_id not in known:
            raise ValueError(f"неизвестное правило: {rule_id}")
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ValueError(f"{rule_id}: нужно True, False или None, а не {value!r}")
        normalized[rule_id] = value
    return normalized


def _format_citation(
    source: Source,
    *,
    kind: str,
    rule_id: str | None = None,
) -> dict[str, Any]:
    return {
        "doc_id": source.doc_id,
        "doc_role": source.doc_role,
        "clause_id": source.clause_id,
        "page": source.page,
        "quote": source.quote,
        "rule_id": rule_id,
        "kind": kind,
    }


def _deduplicate_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []
    for item in citations:
        key = (
            item.get("rule_id"),
            item.get("kind"),
            item.get("doc_id"),
            item.get("clause_id"),
            item.get("page"),
            item.get("quote"),
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _deduplicate_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _open_condition(rule: Rule, confirmed: dict[str, bool]) -> bool:
    """У правила есть условие, которого нет в словаре обстоятельств, и клиент про него не ответил."""
    return rule.unparsed_condition is not None and rule.rule_id not in confirmed


def _evaluate_rule_condition(
    rule: Rule,
    facts: dict[str, bool],
    confirmed: dict[str, bool] | None = None,
) -> tuple[_RuleEvalStatus, list[str]]:
    """Оценивает условия `when` (И) и наличие `unparsed_condition`.

    `confirmed` — ответы клиента про нераспознанные условия: `rule_id -> выполняется или нет`.
    Ответ «нет» делает правило неприменимым, ответ «да» снимает `unparsed_condition`.

    Возвращает `(status, missing_facts)`:
    - `"false"`: хотя бы одно известное условие из `when` нарушено (или клиент сказал, что
      нераспознанное условие не выполняется);
    - `"unknown"`: нарушенных условий нет, но не хватает фактов из `when`;
    - `"unverifiable"`: все условия `when` выполнены, но есть `unparsed_condition`;
    - `"true"`: все условия `when` выполнены и `unparsed_condition` отсутствует.
    """
    confirmed = confirmed or {}
    if rule.unparsed_condition is not None and confirmed.get(rule.rule_id) is False:
        return "false", []
    missing: list[str] = []
    for cond in rule.when:
        fact_name = cond.fact.value
        if fact_name not in facts:
            missing.append(fact_name)
        elif facts[fact_name] != cond.equals:
            return "false", []

    if missing:
        return "unknown", missing
    if _open_condition(rule, confirmed):
        return "unverifiable", []
    return "true", []


def _rules_relying_on_assumption(
    rules: list[Rule],
    facts: dict[str, bool],
    assumed: dict[str, bool],
) -> list[Rule]:
    """Правила, ответ по которым зависит от значения, принятого по умолчанию.

    Правило не берётся, если оно и так не применимо из-за других, известных обстоятельств.
    """
    def possible(rule: Rule) -> bool:
        return all(
            facts.get(c.fact.value, c.equals) == c.equals
            for c in rule.when
            if c.fact.value not in assumed
        )

    by_id = {r.rule_id: r for r in rules}
    result = []
    for rule in rules:
        if not any(c.fact.value in assumed for c in rule.when) or not possible(rule):
            continue
        # Оговорка не важна, если сам запрет заведомо не применим.
        parent = by_id.get(rule.cancels) if rule.cancels else None
        if parent is not None and not possible(parent):
            continue
        result.append(rule)
    return result


def _without_pointer_duplicates(rules: list[Rule]) -> list[Rule]:
    """Убирает правило покрытия, где «условие» — только ссылка на пункт, у которого есть свои правила.

    Так бывает с таблицей рисков листа полиса: «ДТП, п. 4.1». Условия покрытия записаны в самом
    пункте 4.1, и его правила учитываются отдельно. Сама ссылка условием не является: проверить её
    нельзя, и она не должна оставлять ответ «зависит», когда пункт 4.1 уже дал ответ.
    Если пункта с правилами в документе нет (загружен один лист полиса), правило остаётся.
    """
    def target(rule: Rule) -> str | None:
        return clause_reference(rule.unparsed_condition) if rule.unparsed_condition else None

    own_clauses = {r.source.clause_id for r in rules if target(r) is None}
    return [r for r in rules if target(r) is None or target(r) not in own_clauses]


def _clean_amount(value: float) -> int | float:
    rounded = round(value, 2)
    if rounded.is_integer():
        return int(rounded)
    return rounded


def _calculate_payout(
    model: PolicyModel,
    event: Event,
    loss_rub: float | None,
) -> tuple[int | float | None, Deductible | None]:
    """Считает выплату для вердикта `covered`, если это допустимо правилами."""
    if loss_rub is None:
        return None, None
    if loss_rub < 0:
        raise ValueError("loss_rub не может быть отрицательным")
    if event == Event.THEFT:
        return None, None
    if model.payout_blocked or model.sum_insured_rub is None or loss_rub > model.sum_insured_rub:
        return None, None

    event_deductibles = [d for d in model.deductibles if event in d.events]
    if len(event_deductibles) > 1:
        return None, None
    if not event_deductibles:
        return _clean_amount(float(loss_rub)), None

    deductible = event_deductibles[0]
    if deductible.amount_rub is not None:
        ded_rub = deductible.amount_rub
    else:
        if model.sum_insured_rub is None or deductible.percent_of_sum is None:
            return None, None
        ded_rub = model.sum_insured_rub * (deductible.percent_of_sum / 100.0)

    if deductible.kind == "unconditional":
        payout = max(0.0, float(loss_rub) - ded_rub)
        return _clean_amount(payout), deductible

    payout = 0.0 if float(loss_rub) <= ded_rub else float(loss_rub)
    return _clean_amount(payout), deductible


def evaluate(
    model: PolicyModel,
    event: str | Event,
    facts: dict[str, bool] | None,
    loss_rub: float | None = None,
    confirmed: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Оценивает страховое событие строго по шагам 1–5 без обращения к LLM.

    `confirmed` — ответы клиента про условия, которые программа не смогла разобрать сама
    (`rule_id -> условие выполняется`). Без них такие условия остаются «проверьте сами».
    В ответе `missing_conditions` — правила, про условие которых клиента нужно спросить.
    """
    result = _evaluate(model, event, facts, loss_rub, _normalize_confirmed(model, confirmed))
    result.setdefault("missing_conditions", [])
    return result


def _evaluate(
    model: PolicyModel,
    event: str | Event,
    facts: dict[str, bool] | None,
    loss_rub: float | None,
    confirmed: dict[str, bool],
) -> dict[str, Any]:
    event_enum = _normalize_event(event)
    if loss_rub is not None and loss_rub < 0:
        raise ValueError("loss_rub не может быть отрицательным")
    stated_facts = _normalize_facts(facts)
    # О некоторых обстоятельствах не спрашиваем: пока не сказано иное, берём значение по умолчанию.
    defaults = dict(ASSUMED_FACTS)
    if event_enum != Event.ROAD_ACCIDENT:
        defaults.update(ASSUMED_FACTS_OUTSIDE_ROAD_ACCIDENT)
    assumed = {f.value: v for f, v in defaults.items() if f.value not in stated_facts}
    trace: list[dict[str, Any]] = []

    # Шаг 1. Выбран ли этот риск в полисе?
    if model.selected_events is None:
        trace.append({
            "step": 1,
            "check": "selected_events",
            "result": "no_data",
            "reason": "В полисе не найден список застрахованных рисков.",
        })
        return {
            "verdict": Verdict.NO_DATA.value,
            "missing_facts": [],
            "caveat_rules": [],
            "assumed_facts": [],
            "payout_rub": None,
            "citations": [],
            "trace": trace,
        }

    if event_enum not in model.selected_events:
        citations = (
            [_format_citation(model.selected_events_source, kind="selected_events")]
            if model.selected_events_source is not None
            else []
        )
        trace.append({
            "step": 1,
            "check": "selected_events",
            "result": "not_selected",
            "clause_id": model.selected_events_source.clause_id if model.selected_events_source else None,
        })
        return {
            "verdict": Verdict.NOT_COVERED.value,
            "missing_facts": [],
            "caveat_rules": [],
            "assumed_facts": [],
            "payout_rub": None,
            "citations": citations,
            "trace": trace,
        }

    trace.append({
        "step": 1,
        "check": "selected_events",
        "result": "selected",
        "clause_id": model.selected_events_source.clause_id if model.selected_events_source else None,
    })

    # Правила, заменённые условиями полиса (`overrides`), не учитываются.
    overridden_ids = {r.overrides for r in model.rules if r.overrides is not None and event_enum in r.events}
    active_event_rules = [
        r for r in model.rules
        if r.rule_id not in overridden_ids and event_enum in r.events
    ]

    for rule in active_event_rules:
        if rule.unparsed_condition is not None and rule.rule_id in confirmed:
            trace.append({
                "step": 2,
                "check": "condition_confirmed_by_user",
                "rule_id": rule.rule_id,
                "clause_id": rule.source.clause_id,
                "holds": confirmed[rule.rule_id],
            })

    # Значение по умолчанию не должно само приводить к отказу: если какой-то запрет
    # срабатывает именно при нём, это обстоятельство не додумываем, а спрашиваем.
    for rule in active_event_rules:
        if rule.kind == "exclusion":
            for cond in rule.when:
                if assumed.get(cond.fact.value) == cond.equals:
                    del assumed[cond.fact.value]
    known_facts = {**assumed, **stated_facts}

    # Шаг 2. Есть ли карточка, что такое событие вообще покрывается?
    coverage_rules = _without_pointer_duplicates([r for r in active_event_rules if r.kind == "coverage"])
    if not coverage_rules:
        trace.append({
            "step": 2,
            "check": "coverage",
            "result": "no_data",
            "reason": "Нет карточки покрытия для данного события.",
        })
        return {
            "verdict": Verdict.NO_DATA.value,
            "missing_facts": [],
            "caveat_rules": [],
            "assumed_facts": [],
            "payout_rub": None,
            "citations": [],
            "trace": trace,
        }

    matched_coverage: list[Rule] = []
    falsified_coverage: list[Rule] = []
    cov_missing_facts: list[str] = []
    cov_caveats: list[Rule] = []
    cov_depends_rules: list[Rule] = []
    cov_open_conditions: list[str] = []
    cov_depends = False

    for cov in coverage_rules:
        status, missing = _evaluate_rule_condition(cov, known_facts, confirmed)
        if status == "true":
            matched_coverage.append(cov)
        elif status == "false":
            falsified_coverage.append(cov)
        elif status == "unverifiable":
            cov_depends = True
            cov_caveats.append(cov)
            cov_depends_rules.append(cov)
            cov_open_conditions.append(cov.rule_id)
        else:  # "unknown"
            cov_depends = True
            cov_missing_facts.extend(missing)
            cov_depends_rules.append(cov)
            if _open_condition(cov, confirmed):
                cov_caveats.append(cov)
                cov_open_conditions.append(cov.rule_id)

    if not matched_coverage and not cov_depends:
        citations = [
            _format_citation(cov.source, kind=cov.kind, rule_id=cov.rule_id)
            for cov in falsified_coverage
        ]
        trace.append({
            "step": 2,
            "check": "coverage",
            "result": "falsified",
            "rule_ids": [cov.rule_id for cov in falsified_coverage],
        })
        return {
            "verdict": Verdict.NOT_COVERED.value,
            "missing_facts": [],
            "caveat_rules": [],
            "assumed_facts": [],
            "payout_rub": None,
            "citations": _deduplicate_citations(citations),
            "trace": trace,
        }

    trace.append({
        "step": 2,
        "check": "coverage",
        "result": "matched" if matched_coverage else "depends",
        "rule_ids": [cov.rule_id for cov in matched_coverage],
    })

    # Группируем оговорки по отменяемым исключениям.
    carve_backs_by_ex: dict[str, list[Rule]] = {}
    for rule in active_event_rules:
        if rule.kind == "carve_back" and rule.cancels is not None:
            carve_backs_by_ex.setdefault(rule.cancels, []).append(rule)

    # Шаг 3 и Шаг 4. Проверяем исключения и оговорки.
    exclusions = [r for r in active_event_rules if r.kind == "exclusion"]
    blocking_exclusions: list[Rule] = []
    cancelled_pairs: list[tuple[Rule, Rule]] = []
    missing_facts: list[str] = [] if matched_coverage else list(cov_missing_facts)
    missing_conditions: list[str] = [] if matched_coverage else list(cov_open_conditions)
    caveat_rule_objs: list[Rule] = [] if matched_coverage else list(cov_caveats)
    depends_reasons: list[dict[str, Any]] = (
        []
        if matched_coverage
        else [{"rule_id": cov.rule_id} for cov in cov_depends_rules]
    )
    has_blocking_uncertainty = not matched_coverage and cov_depends

    for ex in exclusions:
        ex_status, ex_missing = _evaluate_rule_condition(ex, known_facts, confirmed)
        if ex_status == "false":
            continue

        cbs = carve_backs_by_ex.get(ex.rule_id, [])
        cb_evals = [(cb, *_evaluate_rule_condition(cb, known_facts, confirmed)) for cb in cbs]
        true_cbs = [cb for cb, status, _ in cb_evals if status == "true"]

        if true_cbs:
            # Оговорка точно отменяет запрет — даже если у запрета были неизвестные факты.
            cancelled_pairs.append((ex, true_cbs[0]))
            trace.append({
                "step": 3,
                "check": "exclusion_cancelled",
                "exclusion_id": ex.rule_id,
                "carve_back_id": true_cbs[0].rule_id,
                "clause_id": true_cbs[0].source.clause_id,
            })
            continue

        if _open_condition(ex, confirmed):
            # Запрет с нераспознанным условием не запрещает сам по себе, но уходит в caveat_rules.
            caveat_rule_objs.append(ex)
            trace.append({
                "step": 5,
                "check": "exclusion_caveat",
                "rule_id": ex.rule_id,
                "clause_id": ex.source.clause_id,
            })
            continue

        if ex_status == "true":
            pending_cbs = [
                (cb, status, cb_missing)
                for cb, status, cb_missing in cb_evals
                if status in ("unknown", "unverifiable")
            ]
            if not pending_cbs:
                blocking_exclusions.append(ex)
                trace.append({
                    "step": 3,
                    "check": "exclusion_triggered",
                    "rule_id": ex.rule_id,
                    "clause_id": ex.source.clause_id,
                    "page": ex.source.page,
                })
            else:
                has_blocking_uncertainty = True
                for cb, status, cb_missing in pending_cbs:
                    if status == "unknown":
                        missing_facts.extend(cb_missing)
                    if _open_condition(cb, confirmed):
                        caveat_rule_objs.append(cb)
                        missing_conditions.append(cb.rule_id)
                    depends_reasons.append({
                        "rule_id": cb.rule_id,
                        "cancels": ex.rule_id,
                        "status": status,
                        "missing_facts": cb_missing,
                    })
                trace.append({
                    "step": 4,
                    "check": "carve_back_pending",
                    "exclusion_id": ex.rule_id,
                    "carve_back_ids": [cb.rule_id for cb, _, _ in pending_cbs],
                })
            continue

        # ex_status == "unknown" (нет unparsed_condition, но не хватает фактов в when)
        has_blocking_uncertainty = True
        missing_facts.extend(ex_missing)
        depends_reasons.append({
            "rule_id": ex.rule_id,
            "status": "unknown",
            "missing_facts": ex_missing,
        })
        trace.append({
            "step": 4,
            "check": "exclusion_pending",
            "rule_id": ex.rule_id,
            "missing_facts": ex_missing,
        })

    # Правила, ответ по которым держится на значении по умолчанию, показываем как условие.
    assumed_rules = _rules_relying_on_assumption(active_event_rules, known_facts, assumed)
    caveat_rule_objs.extend(assumed_rules)
    assumed_facts = sorted({c.fact.value for r in assumed_rules for c in r.when if c.fact.value in assumed})

    # Шаг 3: сработал хотя бы один неотменённый запрет.
    if blocking_exclusions:
        citations = [
            _format_citation(ex.source, kind=ex.kind, rule_id=ex.rule_id)
            for ex in blocking_exclusions
        ]
        return {
            "verdict": Verdict.NOT_COVERED.value,
            "missing_facts": [],
            "caveat_rules": [],
            "assumed_facts": [],
            "payout_rub": None,
            "citations": _deduplicate_citations(citations),
            "trace": trace,
        }

    # Шаг 4: не хватает факта или оговорка с нераспознанным условием при сработавшем запрете.
    if has_blocking_uncertainty:
        citations: list[dict[str, Any]] = []
        for rule in caveat_rule_objs:
            citations.append(_format_citation(rule.source, kind=rule.kind, rule_id=rule.rule_id))
        for rid in (r for reason in depends_reasons for r in (reason.get("cancels"), reason["rule_id"])):
            rule_obj = next((r for r in active_event_rules if r.rule_id == rid), None)
            if rule_obj is not None:
                citations.append(
                    _format_citation(rule_obj.source, kind=rule_obj.kind, rule_id=rule_obj.rule_id)
                )
        return {
            "verdict": Verdict.DEPENDS.value,
            "missing_facts": sorted(set(missing_facts)),
            "missing_conditions": _deduplicate_preserve_order(missing_conditions),
            "caveat_rules": _deduplicate_preserve_order([r.rule_id for r in caveat_rule_objs]),
            "assumed_facts": assumed_facts,
            "payout_rub": None,
            "citations": _deduplicate_citations(citations),
            "trace": trace,
        }

    # Шаг 5: покрывается + расчёт выплаты + список «проверьте сами».
    payout_rub, used_deductible = _calculate_payout(model, event_enum, loss_rub)
    citations = []
    if model.selected_events_source is not None:
        citations.append(
            _format_citation(model.selected_events_source, kind="selected_events")
        )
    for cov in matched_coverage:
        citations.append(_format_citation(cov.source, kind=cov.kind, rule_id=cov.rule_id))
    for ex, cb in cancelled_pairs:
        citations.append(_format_citation(ex.source, kind=ex.kind, rule_id=ex.rule_id))
        citations.append(_format_citation(cb.source, kind=cb.kind, rule_id=cb.rule_id))
    for caveat in caveat_rule_objs:
        citations.append(_format_citation(caveat.source, kind=caveat.kind, rule_id=caveat.rule_id))
    if used_deductible is not None:
        citations.append(_format_citation(used_deductible.source, kind="deductible"))

    return {
        "verdict": Verdict.COVERED.value,
        "missing_facts": [],
        "caveat_rules": _deduplicate_preserve_order([r.rule_id for r in caveat_rule_objs]),
        "assumed_facts": assumed_facts,
        "payout_rub": payout_rub,
        "citations": _deduplicate_citations(citations),
        "trace": trace,
    }

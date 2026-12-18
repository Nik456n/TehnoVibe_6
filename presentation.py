"""Тексты для экрана. Здесь только подписи: вердикт и сумму считает engine.py."""
from __future__ import annotations

import re
from typing import Any

from clauses import clause_reference
from schema import Event, Fact, PolicyModel

EVENT_TITLES = {
    Event.ROAD_ACCIDENT: "ДТП",
    Event.THEFT: "Угон",
    Event.NATURAL: "Стихия",
    Event.THIRD_PARTY: "Третьи лица",
    Event.FIRE: "Пожар",
}

QUESTIONS = {
    Fact.DRIVER_LISTED: "Водитель был допущен по полису (вписан или список не ограничен)?",
    Fact.DRIVER_INTOXICATED: "Водитель был в опьянении?",
    Fact.DRIVER_HAS_LICENSE: "У водителя были права нужной категории?",
    Fact.KEYS_OR_DOCS_LEFT_IN_CAR: "Ключи или документы оставались в машине?",
    Fact.KEYS_TAKEN_BY_ROBBERY: "Ключи или документы отняли грабежом или разбоем?",
    Fact.AUTHORITY_CERTIFICATE: "Событие подтверждено компетентным органом (есть документ)?",
    Fact.USED_AS_TAXI: "Машина использовалась как такси?",
    Fact.INTENTIONAL_DAMAGE: "Вы или кто-то по вашему поручению причинили ущерб умышленно?",
}

ANSWERED = {
    Fact.DRIVER_LISTED: ("водитель допущен по полису", "водитель не допущен по полису"),
    Fact.DRIVER_INTOXICATED: ("водитель в опьянении", "водитель трезв"),
    Fact.DRIVER_HAS_LICENSE: ("права есть", "прав нет"),
    Fact.KEYS_OR_DOCS_LEFT_IN_CAR: ("ключи или документы в машине", "ключи и документы не в машине"),
    Fact.KEYS_TAKEN_BY_ROBBERY: ("ключи отняты силой", "ключи силой не отнимали"),
    Fact.AUTHORITY_CERTIFICATE: ("есть документ органа", "документа органа нет"),
    Fact.USED_AS_TAXI: ("работала как такси", "не такси"),
    Fact.INTENTIONAL_DAMAGE: ("умышленный ущерб", "без умысла"),
}

KIND_TITLES = {
    "coverage": "Что покрыто",
    "exclusion": "Исключение",
    "carve_back": "Оговорка «за исключением»",
    "selected_events": "Выбранные риски",
    "deductible": "Франшиза",
    "sum_insured": "Страховая сумма",
}

DOC_TITLES = {"policy": "Полис", "rules": "Правила", "addendum": "Доп. соглашение"}

# Параметры полиса, которые клиент указал сам (см. user_terms.py): это не цитата из документа.
USER_CLAUSE_ID = "user"

# Ответ клиента про условие, которое программа не смогла разобрать сама, приходит вместе с остальными
# ответами под ключом «cond:<rule_id>» (да = условие выполняется). Движок получает их отдельно.
CONDITION_PREFIX = "cond:"


def split_answers(raw: dict[str, bool]) -> tuple[dict[str, bool], dict[str, bool]]:
    """Делит ответы клиента на обстоятельства (Fact) и ответы про нераспознанные условия правил."""
    facts: dict[str, bool] = {}
    confirmed: dict[str, bool] = {}
    for key, value in raw.items():
        if key.startswith(CONDITION_PREFIX):
            confirmed[key[len(CONDITION_PREFIX):]] = value
        else:
            facts[key] = value
    return facts, confirmed


def _shorten(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def condition_question(rule) -> dict[str, str]:
    """Вопрос клиенту про условие, которое нейросеть выписала из пункта, а словарь обстоятельств его не знает."""
    clause = rule.source.clause_id
    quote = _shorten(rule.unparsed_condition)
    if rule.kind == "carve_back":
        text = f"Подходит ли ваш случай под оговорку из п. {clause}: «{quote}»?"
    else:
        text = f"Выполняется ли условие из п. {clause}: «{quote}»?"
    return {"fact": CONDITION_PREFIX + rule.rule_id, "text": text}


def condition_answer_text(rule, holds: bool) -> str:
    clause = rule.source.clause_id
    if rule.kind == "carve_back":
        return f"под оговорку из п. {clause} {'подходит' if holds else 'не подходит'}"
    return f"условие из п. {clause} {'выполняется' if holds else 'не выполняется'}"


_DRIVER_CONDITIONS = {
    "driver_intoxicated": "был трезв",
    "driver_listed": "был допущен по полису",
    "driver_has_license": "имел права",
}


def money(value: float) -> str:
    text = f"{value:,.2f}".removesuffix(".00")
    return text.replace(",", " ").replace(".", ",") + " ₽"


def citation(item: dict[str, Any]) -> dict[str, Any]:
    if item.get("clause_id") == USER_CLAUSE_ID:
        return {
            "doc": "Ваши данные",
            "clause_id": "",
            "page": None,
            "quote": item["quote"],
            "kind": KIND_TITLES.get(item.get("kind"), ""),
            "by_user": True,
        }
    return {
        "doc": DOC_TITLES.get(item.get("doc_role"), "Документ"),
        "clause_id": item["clause_id"],
        "page": item.get("page"),
        "quote": item["quote"],
        "kind": KIND_TITLES.get(item.get("kind"), ""),
    }


def source_citation(source, kind: str) -> dict[str, Any]:
    return citation({**source.model_dump(mode="json"), "kind": kind})


def condition_text(assumed: list[str]) -> str | None:
    """Условие, при котором верен ответ: то, о чём пользователя не спрашивали."""
    parts = []
    if "intentional_damage" in assumed:
        parts.append("вы не причиняли ущерб умышленно и никому этого не поручали")
    driver = [text for fact, text in _DRIVER_CONDITIONS.items() if fact in assumed]
    if driver:
        joined = driver[0] if len(driver) == 1 else ", ".join(driver[:-1]) + " и " + driver[-1]
        parts.append("если машиной в этот момент кто-то управлял, он " + joined)
    if not parts:
        return None
    return "При условии, что " + ", а ".join(parts) + "."


def _event_deductibles(model: PolicyModel, event: Event):
    return [d for d in model.deductibles if event in d.events]


def payout_note(model: PolicyModel, event: Event, loss: float | None, payout: float | None) -> str | None:
    """Почему получилась такая сумма или почему её не считали. Порядок проверок как в движке."""
    if loss is None:
        return None
    deductibles = _event_deductibles(model, event)
    if payout is None:
        if event == Event.THEFT:
            return "При угоне сумму не считаем: порядок выплаты зависит от условий договора."
        if model.payout_blocked:
            return "Франшизы разобраны не полностью."
        if model.sum_insured_rub is None:
            return "Не нашли в полисе страховую сумму."
        if loss > model.sum_insured_rub:
            return f"Ущерб превышает страховую сумму {money(model.sum_insured_rub)}."
        if len(deductibles) > 1:
            return "К этому событию подходят две франшизы."
        return "Для этого случая сумму не считаем."
    if not deductibles:
        return "Франшиза по этому риску в полисе не указана."
    ded = deductibles[0]
    amount = ded.amount_rub
    if amount is None:
        amount = model.sum_insured_rub * ded.percent_of_sum / 100
    if ded.kind == "unconditional":
        return f"Вычли безусловную франшизу {money(amount)}."
    if loss <= amount:
        return f"Ущерб не больше условной франшизы {money(amount)}: выплаты нет."
    return f"Ущерб больше условной франшизы {money(amount)}, поэтому она не вычитается."


def present(
    model: PolicyModel,
    event: Event,
    facts: dict[str, bool],
    loss: float | None,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Превращает ответ движка в то, что показывает экран."""
    verdict = result["verdict"]
    rules = {r.rule_id: r for r in model.rules}
    facts, confirmed = split_answers(facts)
    # Про условие, состоящее только из ссылки на пункт («п. 4.1»), спрашивать нечего: это указатель.
    condition_questions = [
        condition_question(rules[rid]) for rid in result.get("missing_conditions", [])
        if rid in rules and clause_reference(rules[rid].unparsed_condition) is None
    ]
    assumed = result.get("assumed_facts", [])
    caveats = result["caveat_rules"]
    # Ссылка на пункт, который есть в этом же документе, ничего не оставляет на ручную проверку:
    # условия этого пункта движок учитывает сам.
    have = {r.source.clause_id for r in model.rules}
    manual = {rid for rid in caveats
              if rid in rules and rules[rid].unparsed_condition
              and clause_reference(rules[rid].unparsed_condition) not in have}
    # Пункты, которые есть в ответе только как «при условии», прячем под кнопку.
    quiet = {
        rid for rid in caveats
        if rid in rules and rid not in manual and rules[rid].kind != "coverage"
        and any(c.fact.value in assumed for c in rules[rid].when)
    }
    basis, more, check = [], [], []
    for item in result["citations"]:
        rid = item.get("rule_id")
        if rid in manual:
            check.append(citation(item))
        elif rid in quiet:
            more.append(citation(item))
        else:
            basis.append(citation(item))

    title = EVENT_TITLES[event]
    payout = result["payout_rub"]
    steps = {(t.get("step"), t.get("result")) for t in result.get("trace", [])}
    if verdict == "covered":
        if manual:
            badge, tone = "Покрывается, есть оговорка", "warn"
        elif loss is not None and payout is None:
            badge, tone = "Покрывается, сумму не считаем", "warn"
        else:
            badge, tone = "Покрывается", "ok"
        headline = f"{title}: случай входит в покрытие."
        if manual:
            headline += " Одно условие программа проверить не может, оно приведено ниже."
    elif verdict == "not_covered":
        badge, tone = "Не покрывается", "bad"
        if (1, "not_selected") in steps:
            headline = f"{title}: этот риск в полисе не выбран."
        elif (2, "falsified") in steps:
            headline = f"{title}: условие покрытия не выполнено."
        else:
            headline = f"{title}: сработало исключение."
    elif verdict == "depends":
        badge, tone = "Зависит от обстоятельств", "warn"
        if result["missing_facts"] or condition_questions:
            headline = f"{title}: ответьте на вопросы ниже."
        else:
            refs = [clause_reference(rules[rid].unparsed_condition) for rid in manual]
            if refs and all(refs):
                headline = (f"{title}: риск в полисе назван, а условия покрытия описаны в правилах, "
                            "которых в загруженном файле нет.")
            else:
                headline = f"{title}: ответ зависит от условия, которое программа проверить не может."
    else:
        badge, tone = "Нет данных", "unknown"
        if (1, "no_data") in steps:
            headline = f"{title}: неизвестно, входит ли этот риск в ваш полис."
        else:
            headline = f"{title}: в документах не нашли условий, по которым можно ответить."

    covered = verdict == "covered"
    return {
        "verdict": verdict,
        "badge": badge,
        "tone": tone,
        "headline": headline,
        "condition": condition_text(assumed) if verdict in ("covered", "depends") else None,
        "assumed_questions": [{"fact": f.value, "text": text} for f, text in QUESTIONS.items()
                              if f.value in assumed],
        # порядок вопросов как в QUESTIONS: сначала про водителя
        "questions": [{"fact": f.value, "text": text} for f, text in QUESTIONS.items()
                      if f.value in result["missing_facts"]] + condition_questions,
        "answered": [
            {"fact": f, "text": ANSWERED[Fact(f)][0 if value else 1]} for f, value in facts.items()
        ] + [
            {"fact": CONDITION_PREFIX + rid, "text": condition_answer_text(rules[rid], value)}
            for rid, value in confirmed.items() if rid in rules
        ],
        "payout_rub": payout,
        "payout_text": money(payout) if payout is not None else None,
        "payout_note": payout_note(model, event, loss, payout) if covered else None,
        "check_yourself": check,
        "basis": basis,
        "more": more,
        # Список рисков полиса неизвестен: экран предложит клиенту указать его самому.
        "needs_terms": (1, "no_data") in steps,
    }


# Свободный вопрос. Это подсказка по ключевым словам, а не нейросеть: событие подтверждает клиент.
_KEYWORDS = {
    Event.ROAD_ACCIDENT: r"\bдтп\b|авари|врезал|столкн|наезд",
    Event.THEFT: r"угнал|\bугон|украл|кража|похит",
    Event.NATURAL: r"\bград|наводнен|затоп|подтоп|ураган|\bливн|\bливень|молни|землетряс|стихи|\bбур[яюе]\b",
    Event.THIRD_PARTY: r"вандал|хулиган|поцарапал|третьи лиц|неизвестн",
    Event.FIRE: r"пожар|сгорел|загорел|поджог|подожг|возгоран",
}


def guess_event(text: str) -> Event | None:
    """Событие, только если по словам подходит ровно одно."""
    lowered = text.lower().replace("ё", "е")
    found = [event for event, pattern in _KEYWORDS.items() if re.search(pattern, lowered)]
    return found[0] if len(found) == 1 else None

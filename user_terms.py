"""Условия полиса, которые клиент указывает сам: риски, страховая сумма, франшиза.

Зачем. Из PDF мы читаем условия и исключения, а вот какие риски клиент купил, на какую сумму
и с какой франшизой, надёжно из PDF пока не достаётся. Без этого движок честно отвечает
«нет данных». Клиент знает эти параметры из своего полиса: пусть укажет их сам, и «А если»
заработает на условиях загруженного документа.

Принцип «нет цитаты — нет утверждения» сохраняется: данные клиента не выдаются за цитату из
документа. Источник у них особый (`doc_id = "user_input"`, `clause_id = "user"`), экран
подписывает его «Ваши данные», а текст цитаты начинается со слов «Вы указали».
Схему `PolicyModel` это не меняет: используются её же поля.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from presentation import EVENT_TITLES, USER_CLAUSE_ID, money
from schema import Deductible, Event, PolicyModel, Source

USER_DOC_ID = "user_input"
MAX_SUM_RUB = 10_000_000_000


class DeductibleIn(BaseModel):
    """Франшиза так, как её называет клиент: сумма в рублях или процент от страховой суммы."""
    model_config = ConfigDict(extra="forbid")

    kind: Literal["unconditional", "conditional"] = "unconditional"
    amount_rub: Optional[float] = Field(default=None, gt=0, le=MAX_SUM_RUB)
    percent_of_sum: Optional[float] = Field(default=None, gt=0, le=100)

    @model_validator(mode="after")
    def one_size(self):
        if (self.amount_rub is None) == (self.percent_of_sum is None):
            raise ValueError("укажите франшизу либо в рублях, либо в процентах от суммы")
        return self


class UserTermsIn(BaseModel):
    """Что клиент знает о своём полисе.

    Франшиза: `no_deductible = True` («франшизы нет»), `deductible` («франшиза такая-то»)
    или ничего из двух («не знаю»): тогда выплату не считаем.
    """
    model_config = ConfigDict(extra="forbid")

    selected_events: list[Event] = Field(min_length=1)
    sum_insured_rub: Optional[float] = Field(default=None, gt=0, le=MAX_SUM_RUB)
    no_deductible: bool = False
    deductible: Optional[DeductibleIn] = None

    @model_validator(mode="after")
    def consistent(self):
        if self.no_deductible and self.deductible is not None:
            raise ValueError("франшиза не может быть одновременно «нет» и заданной")
        if self.deductible is not None and self.deductible.percent_of_sum is not None \
                and self.sum_insured_rub is None:
            raise ValueError("франшизу в процентах считают от страховой суммы: укажите и сумму")
        return self


def is_user_source(source: Source | None) -> bool:
    return source is not None and source.clause_id == USER_CLAUSE_ID and source.doc_id == USER_DOC_ID


def _user_source(quote: str) -> Source:
    return Source(doc_id=USER_DOC_ID, doc_role="policy", clause_id=USER_CLAUSE_ID, page=1, quote=quote)


def _deductible_quote(deductible: DeductibleIn) -> str:
    if deductible.amount_rub is not None:
        size = money(deductible.amount_rub)
    else:
        size = f"{deductible.percent_of_sum:g}% от страховой суммы"
    kind = "безусловная" if deductible.kind == "unconditional" else "условная"
    return f"Вы указали: {kind} франшиза {size}"


def _same_deductible(found: Deductible, answer: DeductibleIn) -> bool:
    return (found.kind, found.amount_rub, found.percent_of_sum) == (answer.kind, answer.amount_rub, answer.percent_of_sum)


def apply_user_terms(model: PolicyModel, terms: UserTermsIn) -> PolicyModel:
    """Новая модель полиса: правила из документа, параметры из ответа клиента.

    Клиент подтверждает то, что мы прочитали из полиса, и дополняет то, чего там не нашли.
    Если значение совпало с найденным в документе, источником остаётся цитата из полиса.
    Если клиент его изменил или добавил, источник «Ваши данные». Остальное заменяется целиком,
    поэтому повторное применение даёт тот же результат. Исходная модель не меняется.
    """
    chosen = [e for e in Event if e in set(terms.selected_events)]
    titles = ", ".join(EVENT_TITLES[e] for e in chosen)

    keep_risks = (
        model.selected_events is not None
        and model.selected_events_source is not None
        and not is_user_source(model.selected_events_source)
        and set(model.selected_events) == set(chosen)
    )
    risks_source = model.selected_events_source if keep_risks else _user_source(f"Вы указали: {titles}")

    deductibles: list[Deductible] = []
    if terms.deductible is not None:
        found = [d for d in model.deductibles if not is_user_source(d.source)]
        # Франшиза из полиса остаётся с цитатой, если она относится ко всем отмеченным рискам
        # (лишние, снятые клиентом, из неё убираем).
        if len(model.deductibles) == 1 and len(found) == 1 and _same_deductible(found[0], terms.deductible) \
                and set(found[0].events) >= set(chosen):
            deductibles.append(found[0].model_copy(update={"events": chosen}))
        else:
            deductibles.append(Deductible(
                kind=terms.deductible.kind,
                amount_rub=terms.deductible.amount_rub,
                percent_of_sum=terms.deductible.percent_of_sum,
                events=chosen,
                source=_user_source(_deductible_quote(terms.deductible)),
            ))

    data = model.model_dump(mode="python")
    data.update(
        selected_events=chosen,
        selected_events_source=risks_source.model_dump(mode="python"),
        sum_insured_rub=terms.sum_insured_rub,
        sum_is_aggregate=None,
        deductibles=[d.model_dump(mode="python") for d in deductibles],
        # «Не знаю» про франшизу: сумму выплаты не считаем (неизвестно ≠ нет).
        payout_blocked=not (terms.no_deductible or terms.deductible is not None),
    )
    return PolicyModel.model_validate(data)

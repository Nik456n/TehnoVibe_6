"""Контракт v0.1: каноническая модель полиса КАСКО.

Парсер и извлечение ПИШУТ эту модель; движок, объяснение, аудитор и UI её ЧИТАЮТ.
Изменения в контракте — только через тимлида: от него зависят все.

Проверить учебный полис:  python schema.py mock_policy.json
"""
import sys
from enum import Enum
from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Event(str, Enum):
    ROAD_ACCIDENT = "road_accident"  # ДТП
    THEFT = "theft"                  # хищение или угон
    NATURAL = "natural"              # стихийное явление
    THIRD_PARTY = "third_party"      # действия третьих лиц
    FIRE = "fire"                    # пожар


class Fact(str, Enum):
    """Закрытый словарь обстоятельств (все — да/нет). Расширяется по мере разметки."""
    DRIVER_LISTED = "driver_listed"  # допущен по полису: вписан или список не ограничен
    DRIVER_INTOXICATED = "driver_intoxicated"
    DRIVER_HAS_LICENSE = "driver_has_license"
    KEYS_OR_DOCS_LEFT_IN_CAR = "keys_or_docs_left_in_car"
    KEYS_TAKEN_BY_ROBBERY = "keys_taken_by_robbery"
    AUTHORITY_CERTIFICATE = "authority_certificate"
    USED_AS_TAXI = "used_as_taxi"
    INTENTIONAL_DAMAGE = "intentional_damage"  # умысел самого страхователя, не посторонних


# Обстоятельства, о которых пользователя не спрашиваем: пока о них ничего не сказано,
# движок берёт это значение и показывает такое правило в ответе как условие.
ASSUMED_FACTS: dict[Fact, bool] = {Fact.INTENTIONAL_DAMAGE: False}

# Дополнительно для всех событий, кроме ДТП: про водителя не спрашиваем, пока о нём
# ничего не сказано, и считаем, что нарушений за рулём не было.
ASSUMED_FACTS_OUTSIDE_ROAD_ACCIDENT: dict[Fact, bool] = {
    Fact.DRIVER_INTOXICATED: False,
    Fact.DRIVER_LISTED: True,
    Fact.DRIVER_HAS_LICENSE: True,
}


# Виды правил, которые попадают в модель полиса и которые читает движок.
RuleKind = Literal["coverage", "exclusion", "carve_back"]  # carve_back = «за исключением…»
RULE_KINDS = get_args(RuleKind)
# Что нейросеть может вернуть про один пункт: к трём видам правил добавляется `other` —
# пункт не про покрытие и запреты (франшиза, срок договора, возврат премии, обязанности).
# Такой пункт в правила полиса НЕ попадает, а записывается отдельно как OtherNote.
DRAFT_KINDS = RULE_KINDS + ("other",)
# Тема пункта `other`. Необязательна: если нейросеть не уверена, тему не указывают.
OtherTopic = Literal["deductible", "contract_condition", "premium_refund", "obligation"]
OTHER_TOPICS = get_args(OtherTopic)


class Verdict(str, Enum):
    COVERED = "covered"
    NOT_COVERED = "not_covered"
    DEPENDS = "depends"
    NO_DATA = "no_data"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(Strict):
    doc_id: str
    doc_role: Literal["policy", "addendum", "rules"]
    clause_id: str
    page: int = Field(ge=1)
    quote: str = Field(min_length=10)


class Condition(Strict):
    fact: Fact
    equals: bool


class Rule(Strict):
    rule_id: str
    kind: RuleKind
    events: list[Event] = Field(min_length=1)
    when: list[Condition] = []                 # все условия сразу (И); для ИЛИ — два правила
    unparsed_condition: Optional[str] = None   # условие, которого нет в словаре Fact
    cancels: Optional[str] = None              # только carve_back: какое исключение отменяет
    overrides: Optional[str] = None            # правило полиса заменяет пункт Правил
    source: Source
    quote_verified: bool = False               # ставит программная проверка цитаты
    quote_repaired: bool = False               # цитату программа поправила до дословной (см. assemble)

    @field_validator("unparsed_condition")
    @classmethod
    def empty_means_none(cls, value):
        """Пустая строка от нейросети означает «условия нет»."""
        return (value.strip() or None) if value else None


class Deductible(Strict):
    """Франшиза. Задаётся ровно одно: сумма в рублях или процент страховой суммы."""
    kind: Literal["conditional", "unconditional"]
    amount_rub: Optional[float] = Field(default=None, gt=0)
    percent_of_sum: Optional[float] = Field(default=None, gt=0, le=100)
    events: list[Event] = Field(min_length=1)
    source: Source

    @model_validator(mode="after")
    def one_size(self):
        if (self.amount_rub is None) == (self.percent_of_sum is None):
            raise ValueError("нужно ровно одно из amount_rub / percent_of_sum")
        return self


class OtherNote(Strict):
    """Пункт вне разбора на покрытие и запреты: франшиза, срок договора, возврат премии, обязанности.

    В вердикты не участвует: движок и объяснение эту запись не читают. Она нужна, чтобы такие
    пункты не терялись и не превращались в правила (обязанность страхователя — не покрытие).
    """
    note_id: str
    topic: Optional[OtherTopic] = None
    events: list[Event] = []
    source: Source
    quote_verified: bool = False
    quote_repaired: bool = False


class PolicyModel(Strict):
    schema_version: Literal["0.1"] = "0.1"
    product: Literal["kasko"] = "kasko"
    insurer: str
    synthetic: bool                                   # учебный документ или настоящий
    selected_events: Optional[list[Event]] = None     # None = в полисе не нашли
    selected_events_source: Optional[Source] = None   # где в полисе перечислены риски
    sum_insured_rub: Optional[float] = Field(default=None, gt=0)
    sum_is_aggregate: Optional[bool] = None
    deductibles: list[Deductible] = []
    payout_blocked: bool = False                      # франшизы разобраны не полностью: выплату не считать
    rules: list[Rule]

    @model_validator(mode="after")
    def links_are_valid(self):
        if (self.selected_events is None) != (self.selected_events_source is None):
            raise ValueError("selected_events и selected_events_source задаются вместе")
        by_id = {r.rule_id: r for r in self.rules}
        if len(by_id) != len(self.rules):
            raise ValueError("rule_id должны быть уникальны")
        for r in self.rules:
            if (r.kind == "carve_back") != (r.cancels is not None):
                raise ValueError(f"{r.rule_id}: cancels обязателен у carve_back и только у него")
            if r.cancels and (r.cancels not in by_id or by_id[r.cancels].kind != "exclusion"):
                raise ValueError(f"{r.rule_id}: cancels должен указывать на исключение")
            if r.overrides and r.overrides not in by_id:
                raise ValueError(f"{r.rule_id}: overrides указывает на несуществующее правило")
        return self


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:
        model = PolicyModel.model_validate_json(fh.read())
    print(f"OK: {model.insurer}, правил {len(model.rules)}, франшиз {len(model.deductibles)}")

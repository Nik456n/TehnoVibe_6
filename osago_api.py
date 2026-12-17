"""Маршруты ОСАГО: страница /osago и два запроса. Подключается к app.py одним роутером.

Модуль не знает про КАСКО: расчёт целиком в osago.py, здесь только HTTP.
"""
from __future__ import annotations

import pathlib
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import osago

ROOT = pathlib.Path(__file__).resolve().parent
router = APIRouter()


class OsagoScenarioIn(BaseModel):
    event: str
    facts: dict[str, Optional[bool]] = Field(default_factory=dict)
    property_loss_rub: Optional[float] = Field(default=None, ge=0, le=1e12)
    health_loss_rub: Optional[float] = Field(default=None, ge=0, le=1e12)
    paid_rub: Optional[float] = Field(default=None, ge=0, le=1e12)


@router.get("/osago", include_in_schema=False)
def osago_page() -> FileResponse:
    return FileResponse(ROOT / "web" / "osago.html")


@router.get("/osago/pack")
def osago_pack() -> dict:
    return osago.describe()


@router.post("/osago/scenario")
def osago_scenario(body: OsagoScenarioIn) -> dict:
    try:
        return osago.evaluate(
            body.event,
            body.facts,
            property_loss_rub=body.property_loss_rub,
            health_loss_rub=body.health_loss_rub,
            paid_rub=body.paid_rub,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

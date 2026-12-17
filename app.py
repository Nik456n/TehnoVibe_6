"""Сервер «Страхового разбора»: отдаёт страницу и вызывает проверяемый код проекта.

Запуск из корня репозитория:  uvicorn app:app --reload
Страница: http://127.0.0.1:8000        Проверка запросов: http://127.0.0.1:8000/docs

Модули pipeline.py, explain.py и gaps.py подключаются сами, когда появятся в репозитории.
"""
from __future__ import annotations

import importlib
import json
import logging
import pathlib
import tempfile
import threading
import uuid
from collections import OrderedDict
from functools import lru_cache
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import presentation
import usage_limit
from assemble import assemble
from engine import evaluate
from schema import Event, PolicyModel

ROOT = pathlib.Path(__file__).parent
DEMO = ROOT / "demo_data" / "severpolis"
MAX_PDF_BYTES = 20 * 1024 * 1024
log = logging.getLogger("app")


def _optional(module: str, name: str):
    """Функция из модуля, который может быть ещё не написан."""
    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            log.warning("%s не подключён: %s", module, exc)
        return None
    except Exception as exc:  # сломанный модуль не должен ронять весь сервер
        log.warning("%s не подключён: %s", module, exc)
        return None


analyze = _optional("pipeline", "analyze")
document_from_pdf = _optional("pipeline", "document_from_pdf")
extract_document = _optional("extract", "extract_document")
explain = _optional("explain", "explain")
find_gaps = _optional("gaps", "find_gaps")

MAX_UPLOADED_POLICIES = 32
MAX_EXTRACT_CLAUSES = 60  # больше пунктов в нейросеть не отправляем: долго и дорого
UPLOAD_NOTICE = (
    "Пробный разбор. Мы прочитали пункты документа, но выбранные риски, сумму и франшизу "
    "из PDF пока не извлекаем, поэтому ответы в «А если» могут быть «нет данных»."
)
_UPLOADED_POLICIES: OrderedDict[str, PolicyModel] = OrderedDict()
_UPLOADED_LOCK = threading.Lock()

app = FastAPI(title="Страховой разбор")

import osago_api  # noqa: E402  ОСАГО: отдельный модуль, подключается одним роутером
app.include_router(osago_api.router)


def _read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def load_example() -> tuple[PolicyModel, dict[str, str]]:
    """Учебный пример: демо-данные «СеверПолис», а если их нет, то mock_policy.json."""
    if not DEMO.is_dir():
        model = PolicyModel.model_validate_json((ROOT / "mock_policy.json").read_text(encoding="utf-8"))
        return model, {"policy_file": "Учебный полис КАСКО", "rules_title": "Учебные правила КАСКО",
                       "rules_edition": ""}
    meta = _read_json(DEMO / "meta.json")
    if analyze is not None:
        try:
            return PolicyModel.model_validate(_plain(analyze(str(DEMO))["policy"])), meta
        except Exception as exc:
            log.warning("pipeline.analyze не сработал, собираю напрямую: %s", exc)
    documents = [
        {"doc_id": "severpolis_rules", "doc_role": "rules",
         "clauses": _read_json(DEMO / "rules_clauses.json"),
         "rule_drafts": _read_json(DEMO / "rules_drafts.json")},
        {"doc_id": "severpolis_demo", "doc_role": "policy",
         "clauses": _read_json(DEMO / "policy_clauses.json"), "rule_drafts": {}},
    ]
    return assemble(documents, policy_terms=_read_json(DEMO / "policy_terms.json"))["policy"], meta


def _plain(value: Any) -> Any:
    """Объекты pydantic из чужих модулей превращает в обычные словари."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _screen_citations(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Цитаты фразы или находки: список "citations" либо quote и clause_id прямо в ней."""
    found = item.get("citations") or ([item] if item.get("quote") else [])
    return [
        presentation.citation({**c, "kind": ""})
        for c in found
        if isinstance(c, dict) and c.get("quote") and c.get("clause_id")
    ]


# Разделы ответа explain(model) и их названия на экране.
SECTIONS = [
    ("when_covered", "Когда заплатят"),
    ("when_not_covered", "Когда не заплатят"),
    ("carve_backs", "Оговорки «за исключением»"),
    ("check_yourself", "Проверьте сами"),
]


def _event_group(raw: dict[str, Any]) -> dict[str, Any]:
    """Одно событие из ответа explain. Одинаковую цитату внутри события показываем один раз."""
    shown: set[tuple[str, str]] = set()
    sections = []
    for key, title in SECTIONS:
        items = []
        for phrase in raw.get(key) or []:
            citations = _screen_citations(phrase)
            # Утверждение о документе без цитаты не показываем, а «не нашли» показываем.
            if not phrase.get("text") or (phrase.get("found") and not citations):
                continue
            fresh = [c for c in citations if (c["clause_id"], c["quote"]) not in shown]
            shown.update((c["clause_id"], c["quote"]) for c in fresh)
            items.append({"text": phrase["text"], "citations": fresh})
        if items:
            sections.append({"title": title, "items": items})
    event = Event(raw["event"])
    return {"event": event.value, "title": presentation.EVENT_TITLES[event],
            "summary": raw.get("summary") or "", "sections": sections}


def _explanation(model: PolicyModel) -> dict[str, Any]:
    if explain is not None:
        try:
            data = _plain(explain(model))
            groups = [_event_group(data["events"][e.value]) for e in Event]
            deductibles = [p["text"] for p in data.get("deductibles") or [] if p.get("found")]
            return {"ready": True, "groups": groups, "deductible_texts": deductibles}
        except Exception as exc:
            log.warning("explain не сработал или изменил формат ответа: %r", exc)
    # Пока объяснителя нет, показываем пункты документов как есть, без пересказа.
    groups = []
    for event in model.selected_events or list(Event):
        citations = [presentation.source_citation(r.source, r.kind)
                     for r in model.rules if event in r.events]
        groups.append({"event": event.value, "title": presentation.EVENT_TITLES[event], "summary": "",
                       "sections": [{"title": "", "items": [{"text": "", "citations": citations}]}]})
    return {"ready": False, "groups": groups, "deductible_texts": []}


def _gaps(model: PolicyModel) -> dict[str, Any]:
    if find_gaps is None:
        return {"ready": False, "items": []}
    try:
        items = [{"title": item["title"], "status": item.get("status"),
                  "citations": _screen_citations(item), "market": item.get("market")}
                 for item in _plain(find_gaps(model))]
    except Exception as exc:
        log.warning("find_gaps не сработал: %s", exc)
        return {"ready": False, "items": []}
    return {"ready": True, "items": items}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


def _policy_payload(
    model: PolicyModel,
    meta: dict[str, str],
    *,
    policy_id: str | None = None,
    file_name: str | None = None,
) -> dict[str, Any]:
    selected = model.selected_events
    base = model.sum_insured_rub or 1_000_000
    payload: dict[str, Any] = {
        "files": meta,
        "insurer": model.insurer,
        "synthetic": model.synthetic,
        "events": [
            {"code": e.value, "title": presentation.EVENT_TITLES[e],
             "selected": None if selected is None else e in selected}
            for e in Event
        ],
        "sum_insured": presentation.money(model.sum_insured_rub) if model.sum_insured_rub else None,
        "risks_source": (presentation.source_citation(model.selected_events_source, "selected_events")
                         if model.selected_events_source else None),
        "deductibles": [
            {"kind": "безусловная" if d.kind == "unconditional" else "условная",
             "size": presentation.money(d.amount_rub) if d.amount_rub else f"{d.percent_of_sum:g}% суммы",
             "events": [presentation.EVENT_TITLES[e] for e in d.events],
             "citation": presentation.source_citation(d.source, "deductible")}
            for d in model.deductibles
        ],
        "loss_presets": [20_000, 80_000, int(base) + 100_000],
        "explanation": _explanation(model),
        "gaps": _gaps(model),
    }
    if policy_id is not None:
        payload["policy_id"] = policy_id
    if file_name is not None:
        payload["file_name"] = file_name
    return payload


def _store_uploaded_policy(model: PolicyModel) -> str:
    policy_id = uuid.uuid4().hex
    with _UPLOADED_LOCK:
        _UPLOADED_POLICIES[policy_id] = model
        while len(_UPLOADED_POLICIES) > MAX_UPLOADED_POLICIES:
            _UPLOADED_POLICIES.popitem(last=False)
    return policy_id


@app.get("/policy")
def policy() -> dict[str, Any]:
    model, meta = load_example()
    return _policy_payload(model, meta)


class ScenarioIn(BaseModel):
    event: Event
    facts: dict[str, bool] = Field(default_factory=dict)
    loss_rub: Optional[float] = Field(default=None, ge=0, le=1e12)
    policy_id: Optional[str] = None


@app.post("/scenario")
def scenario(body: ScenarioIn) -> dict[str, Any]:
    if body.policy_id is not None:
        with _UPLOADED_LOCK:
            model = _UPLOADED_POLICIES.get(body.policy_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Загруженный полис не найден. Загрузите PDF ещё раз.")
    else:
        model, _ = load_example()
    try:
        result = evaluate(model, body.event, body.facts, body.loss_rub)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return presentation.present(model, body.event, body.facts, body.loss_rub, result)


class QuestionIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.post("/question")
def question(body: QuestionIn) -> dict[str, Any]:
    event = presentation.guess_event(body.text)
    if event is None:
        return {"event": None, "title": None}
    return {"event": event.value, "title": presentation.EVENT_TITLES[event]}


def _has_text_layer(data: bytes) -> bool | None:
    """True/False, есть ли в PDF текст; None, если проверить нечем."""
    try:
        import pymupdf
    except ImportError:
        return None
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return any(page.get_text().strip() for page in doc)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Не удалось прочитать документ: файл повреждён.",
        ) from exc


def _analyze_pdf_bytes(data: bytes, file_name: str, request: Request) -> dict[str, Any]:
    """Цепочка разбора PDF клиента: document_from_pdf -> extract -> assemble."""
    if document_from_pdf is None or extract_document is None:
        raise HTTPException(
            status_code=503,
            detail="Не удалось прочитать документ: модуль разбора сейчас недоступен.",
        )

    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            tmp_path = pathlib.Path(tmp.name)

        safe_name = pathlib.Path(file_name or "policy.pdf").name
        doc_id = pathlib.Path(safe_name).stem or "uploaded_policy"
        try:
            doc = document_from_pdf(tmp_path, doc_id, "policy")
        except Exception as exc:
            log.warning("document_from_pdf не сработал для %s: %s", safe_name, exc)
            raise HTTPException(
                status_code=422,
                detail="Не удалось прочитать документ: ошибка разбора PDF.",
            ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    clauses = doc.get("clauses") or []
    if not clauses:
        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать документ: в PDF не найден текст пунктов.",
        )

    # Для короткого полиса без выделенных разделов пробуем извлечь из всех пунктов.
    if not doc.get("to_extract") and len(clauses) <= 25:
        doc["to_extract"] = [str(c["clause_id"]) for c in clauses]
    if not doc.get("to_extract"):
        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать документ: не найдено пунктов о рисках и исключениях.",
        )

    if len(doc["to_extract"]) > MAX_EXTRACT_CLAUSES:
        raise HTTPException(
            status_code=422,
            detail=(
                "Не удалось прочитать документ: слишком большой документ "
                f"(нужно разобрать {len(doc['to_extract'])} пунктов, максимум {MAX_EXTRACT_CLAUSES}). "
                "Загрузите сам полис, а не правила страхования целиком."
            ),
        )

    # Лимит считаем здесь: файл уже проверен, дальше начнутся траты токенов GigaChat.
    usage_limit.guard(request)

    try:
        # Кэш выключен: тексты чужих документов не должны оседать на диске сервера.
        extract_document(doc, cache_dir=None)
    except Exception as exc:
        log.warning("extract_document не сработал для %s: %s", safe_name, exc)
        raise HTTPException(
            status_code=503,
            detail="Не удалось прочитать документ: сервис GigaChat сейчас недоступен.",
        ) from exc

    errors = doc.get("errors") or []
    to_extract = doc.get("to_extract") or []
    if doc.get("aborted") or (to_extract and len(errors) >= len(to_extract)):
        raise HTTPException(
            status_code=503,
            detail="Не удалось прочитать документ: сервис GigaChat сейчас недоступен.",
        )

    try:
        assembled = assemble([doc], insurer="Загруженный документ", synthetic=False)
    except Exception as exc:
        log.warning("assemble не сработал для %s: %s", safe_name, exc)
        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать документ: не удалось собрать карточки полиса.",
        ) from exc

    model = assembled["policy"]
    policy_id = _store_uploaded_policy(model)
    meta = {
        "policy_file": safe_name,
        "rules_title": "Загруженный документ",
        "rules_edition": "",
    }
    payload = _policy_payload(model, meta, policy_id=policy_id, file_name=safe_name)
    payload["status"] = "ok"
    payload["notice"] = UPLOAD_NOTICE
    payload["unresolved_count"] = len(assembled.get("unresolved") or [])
    payload["errors_count"] = len(errors)
    return payload


@app.post("/analyze")
async def analyze_upload(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    """Принимает PDF клиента и прогоняет цепочку: парсер -> извлечение -> сборка.

    Файл на диске не хранится (временный файл удаляется сразу после чтения).
    """
    data = await file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="Файл больше 20 МБ.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Это не PDF.")
    if _has_text_layer(data) is False:
        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать документ: в PDF нет текстового слоя (это скан). Нужен PDF с текстом.",
        )
    # Разбор идёт минуты: в отдельном потоке, чтобы сайт не вставал для остальных.
    return await run_in_threadpool(_analyze_pdf_bytes, data, file.filename or "policy.pdf", request)

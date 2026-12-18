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
from user_terms import UserTermsIn, apply_user_terms, is_user_source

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
read_policy_terms = _optional("policy_terms_reader", "read_policy_terms")

MAX_UPLOADED_POLICIES = 32
MAX_EXTRACT_CLAUSES = 60  # больше пунктов в нейросеть не отправляем: долго и дорого
UPLOAD_NOTICE = (
    "Пробный разбор. Условия и исключения прочитаны из вашего PDF. Какие риски куплены, "
    "на какую сумму и с какой франшизой, проверьте и подтвердите: без этого «А если» не ответит."
)
UPLOAD_NOTICE_FOUND = (
    "Условия и исключения прочитаны из вашего PDF. Риски, сумма и франшиза найдены в полисе "
    "(с цитатами), но вы их ещё не подтвердили."
)
UPLOAD_NOTICE_WITH_TERMS = (
    "Условия и исключения прочитаны из вашего PDF. Риски, сумма и франшиза: то, что мы нашли в полисе "
    "(с цитатой), и то, что указали вы («Ваши данные»)."
)
_UPLOADED_POLICIES: OrderedDict[str, PolicyModel] = OrderedDict()
_UPLOADED_META: dict[str, dict[str, str]] = {}
_UPLOADED_READ: dict[str, dict[str, Any]] = {}  # что прочитали из полиса: цитата суммы, подсказки, подтверждение
_UPLOADED_LOCK = threading.Lock()

app = FastAPI(title="Страховой разбор")

import osago_api  # noqa: E402  ОСАГО: отдельный модуль, подключается одним роутером
app.include_router(osago_api.router)


def _read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def load_example() -> tuple[PolicyModel, dict[str, str]]:
    """Учебный пример: демо-данные «СеверПолис», а если их нет, то data/synthetic/mock_policy.json."""
    if not DEMO.is_dir():
        model = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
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
    ("check_yourself", "Если сомневаетесь, сверьте с текстом"),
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
    read: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = model.selected_events
    base = model.sum_insured_rub or 1_000_000
    by_user = is_user_source(model.selected_events_source)
    read = read or {}
    payload: dict[str, Any] = {
        "files": meta,
        "insurer": model.insurer,
        "synthetic": model.synthetic,
        # Загруженный полис без списка рисков: экран просит клиента указать условия полиса.
        "needs_terms": policy_id is not None and selected is None,
        # Риски, сумму и франшизу указал клиент, а не прочитали из документа.
        "terms_by_user": by_user,
        "payout_blocked": model.payout_blocked,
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
        payload.update(_terms_payload(model, read))
    if file_name is not None:
        payload["file_name"] = file_name
    return payload


def _terms_payload(model: PolicyModel, read: dict[str, Any]) -> dict[str, Any]:
    """Условия загруженного полиса для экрана подтверждения: что прочитали из PDF и что указал клиент."""
    from_doc_risks = model.selected_events is not None and not is_user_source(model.selected_events_source)
    from_doc_deductibles = [d for d in model.deductibles if not is_user_source(d.source)]
    sum_cite = read.get("sum_cite") if read.get("sum_from_doc") and model.sum_insured_rub else None
    first = model.deductibles[0] if model.deductibles else None
    # Риски из других пунктов полиса проверены по тексту, но в разбор идёт один пункт: пока клиент не подтвердил,
    # показываем их отдельной цитатой и отмечаем сразу. После подтверждения остаётся то, что выбрал клиент.
    extras = [] if read.get("confirmed") or not from_doc_risks else list(read.get("risks_extra") or [])
    prefill_events = {e.value for e in model.selected_events or []} | {e for item in extras for e in item["events"]}
    return {
        # Хоть что-то подтверждено цитатой из полиса: экран просит проверить, а не заполнять с нуля.
        "terms_found": bool(from_doc_risks or from_doc_deductibles or sum_cite),
        "terms_confirmed": bool(read.get("confirmed")),
        "terms_notes": list(read.get("notes") or []),
        "terms_prefill": {
            "events": [e.value for e in Event if e.value in prefill_events],
            "sum": model.sum_insured_rub,
            "deductible_mode": "some" if first else ("unknown" if model.payout_blocked else "none"),
            "deductible": None if first is None else {
                "kind": first.kind,
                "unit": "rub" if first.amount_rub is not None else "percent",
                "size": first.amount_rub if first.amount_rub is not None else first.percent_of_sum,
            },
        },
        # Цитаты показываем только для найденного в документе; указанное клиентом подписано отдельно.
        "terms_cites": {
            "risks": presentation.source_citation(model.selected_events_source, "selected_events")
            if from_doc_risks else None,
            "risks_extra": [
                presentation.citation({
                    "clause_id": item["clause_id"], "page": item.get("page"), "quote": item["quote"],
                    "doc_role": "policy", "kind": "selected_events",
                })
                for item in extras
            ],
            "sum": presentation.citation({**sum_cite, "doc_role": "policy", "kind": "sum_insured"}) if sum_cite else None,
            "deductible": presentation.source_citation(from_doc_deductibles[0].source, "deductible")
            if from_doc_deductibles else None,
        },
    }


def _store_uploaded_policy(
    model: PolicyModel,
    meta: dict[str, str] | None = None,
    read: dict[str, Any] | None = None,
) -> str:
    policy_id = uuid.uuid4().hex
    with _UPLOADED_LOCK:
        _UPLOADED_POLICIES[policy_id] = model
        _UPLOADED_META[policy_id] = dict(meta or {})
        _UPLOADED_READ[policy_id] = dict(read or {})
        while len(_UPLOADED_POLICIES) > MAX_UPLOADED_POLICIES:
            old_id, _ = _UPLOADED_POLICIES.popitem(last=False)
            _UPLOADED_META.pop(old_id, None)
            _UPLOADED_READ.pop(old_id, None)
    return policy_id


@app.get("/policy")
def policy() -> dict[str, Any]:
    model, meta = load_example()
    return _policy_payload(model, meta)


@app.post("/policy/{policy_id}/terms")
def set_policy_terms(policy_id: str, body: UserTermsIn) -> dict[str, Any]:
    """Клиент указывает, какие риски куплены, сумму и франшизу загруженного полиса.

    Условия и исключения остаются из документа, а параметры полиса берутся из ответа клиента
    и на экране подписаны «Ваши данные». Нейросеть здесь не вызывается, лимит не тратится.
    """
    with _UPLOADED_LOCK:
        model = _UPLOADED_POLICIES.get(policy_id)
        meta = dict(_UPLOADED_META.get(policy_id) or {})
        read = dict(_UPLOADED_READ.get(policy_id) or {})
    if model is None:
        raise HTTPException(status_code=404, detail="Загруженный полис не найден. Загрузите PDF ещё раз.")
    try:
        updated = apply_user_terms(model, body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Не удалось применить условия полиса: {exc}") from exc
    # Сумму, найденную в полисе, считаем найденной, пока клиент её не изменил.
    read["sum_from_doc"] = bool(read.get("sum_from_doc")) and body.sum_insured_rub == model.sum_insured_rub
    read["confirmed"] = True
    with _UPLOADED_LOCK:
        if policy_id not in _UPLOADED_POLICIES:  # пока считали, полис вытеснили новые загрузки
            raise HTTPException(status_code=404, detail="Загруженный полис не найден. Загрузите PDF ещё раз.")
        _UPLOADED_POLICIES[policy_id] = updated
        _UPLOADED_READ[policy_id] = read
    meta.setdefault("policy_file", "")
    payload = _policy_payload(updated, meta, policy_id=policy_id, file_name=meta["policy_file"] or None, read=read)
    payload["status"] = "ok"
    payload["notice"] = UPLOAD_NOTICE_WITH_TERMS
    return payload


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
    facts, confirmed = presentation.split_answers(body.facts)
    try:
        result = evaluate(model, body.event, facts, body.loss_rub, confirmed)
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

    # Риски, сумма и франшиза: отдельный вызов, каждая находка проверена по тексту (policy_terms_reader.py).
    # Если не получилось, это не ошибка: экран попросит клиента указать условия сам.
    read: dict[str, Any] = {}
    if read_policy_terms is not None:
        try:
            read = read_policy_terms(doc) or {}
        except Exception as exc:
            log.warning("read_policy_terms не сработал для %s: %s", safe_name, exc)
    if read.get("error"):
        log.warning("Условия полиса не прочитаны для %s: %s", safe_name, str(read["error"])[:200])
    if read.get("terms"):
        doc["policy_terms"] = read["terms"]

    try:
        assembled = assemble([doc], insurer="Загруженный документ", synthetic=False)
    except Exception as exc:
        log.warning("assemble не сработал для %s: %s", safe_name, exc)
        raise HTTPException(
            status_code=422,
            detail="Не удалось прочитать документ: не удалось собрать карточки полиса.",
        ) from exc

    model = assembled["policy"]
    meta = {
        "policy_file": safe_name,
        "rules_title": "Загруженный документ",
        "rules_edition": "",
    }
    read_info = {
        "sum_cite": read.get("sum_cite"),
        "risks_extra": list(read.get("risks_extra") or []),
        "sum_from_doc": bool(read.get("sum_cite")) and model.sum_insured_rub is not None,
        "notes": list(read.get("notes") or []),
        "confirmed": False,
    }
    policy_id = _store_uploaded_policy(model, meta, read_info)
    payload = _policy_payload(model, meta, policy_id=policy_id, file_name=safe_name, read=read_info)
    payload["status"] = "ok"
    payload["notice"] = UPLOAD_NOTICE_FOUND if model.selected_events is not None else UPLOAD_NOTICE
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

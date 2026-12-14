"""Склейка анализа полиса КАСКО без нейросети (на готовых данных или извлечённых документах)."""
from __future__ import annotations

import json
import pathlib
from typing import Any, Sequence

import assemble
import explain
import gaps
from schema import PolicyModel

DEFAULT_DEMO_DIR = pathlib.Path("demo_data") / "severpolis"


def _read_json(path: pathlib.Path, *, default: Any = None, required: bool = False) -> Any:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Не найден обязательный файл: {path}")
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_folder(folder: str | pathlib.Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Читает подготовленные JSON-файлы парсера (№1) и черновики правил (№2) из папки."""
    root = pathlib.Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Папка с данными полиса не найдена: {root}")

    meta = _read_json(root / "meta.json", default={})
    rules_clauses = _read_json(root / "rules_clauses.json", default=[])
    rules_drafts = _read_json(root / "rules_drafts.json", default={})
    policy_clauses = _read_json(root / "policy_clauses.json", default=[])
    policy_drafts = _read_json(root / "policy_drafts.json", default={})
    policy_terms = _read_json(root / "policy_terms.json", default=None)

    if not rules_clauses and not policy_clauses:
        raise FileNotFoundError(f"В папке {root} нет ни rules_clauses.json, ни policy_clauses.json")

    base_name = root.name
    documents: list[dict[str, Any]] = []
    if rules_clauses:
        documents.append({
            "doc_id": meta.get("rules_doc_id") or f"{base_name}_rules",
            "doc_role": "rules",
            "clauses": rules_clauses,
            "rule_drafts": rules_drafts,
        })
    if policy_clauses:
        documents.append({
            "doc_id": meta.get("policy_doc_id") or f"{base_name}_demo",
            "doc_role": "policy",
            "clauses": policy_clauses,
            "rule_drafts": policy_drafts,
        })
    return documents, policy_terms


def document_from_pdf(
    path: str | pathlib.Path,
    doc_id: str,
    doc_role: str,
) -> dict[str, Any]:
    """PDF -> документ для сборки (`assemble.assemble`).

    `clauses` — все пункты документа: по ним сборка проверяет цитаты и связывает оговорки.
    `to_extract` — номера пунктов, которые стоит отправить в нейросеть (риски и исключения).
    Пустой `clauses` значит, что в PDF нет текстового слоя (скан) или структура не распознана.
    """
    if doc_role not in ("policy", "addendum", "rules"):
        raise ValueError(f"doc_role должен быть policy, addendum или rules, получено {doc_role!r}")
    import pdf_parser  # PyMuPDF нужен только для разбора PDF, сайту на демо-данных он не нужен

    clauses = pdf_parser.parse(path)
    to_extract = [str(c["clause_id"]) for c in pdf_parser.select_sections(clauses)]
    return {"doc_id": doc_id, "doc_role": doc_role, "clauses": clauses, "to_extract": to_extract}


def analyze_documents(
    documents: list[dict[str, Any]],
    *,
    policy_terms: dict[str, Any] | None = None,
    market_models: Sequence[PolicyModel] = (),
) -> dict[str, Any]:
    """Собирает модель полиса из разобранных документов; точка подстановки №1 и №2."""
    assembled = assemble.assemble(documents, policy_terms=policy_terms)
    policy = assembled["policy"]
    return {
        "policy": policy,
        "explanation": explain.explain(policy),
        "gaps": gaps.find_gaps(policy, market_models=market_models),
        "unresolved": assembled["unresolved"],
        "other_notes": assembled["other_notes"],
    }


def analyze(
    folder: str | pathlib.Path = DEFAULT_DEMO_DIR,
    *,
    market_models: Sequence[PolicyModel] = (),
) -> dict[str, Any]:
    """Полный анализ полиса из папки (входная точка для веб-сервера)."""
    documents, policy_terms = load_folder(folder)
    return analyze_documents(
        documents,
        policy_terms=policy_terms,
        market_models=market_models,
    )

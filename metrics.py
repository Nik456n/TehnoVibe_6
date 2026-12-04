"""Подсчёт метрик качества: совпадение сценариев «а если…» и точность/полнота исключений."""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from typing import Any

import engine
import pipeline
from schema import PolicyModel

_VERDICT_MAP: dict[str, str] = {
    "covered": "covered",
    "покрывается": "covered",
    "not_covered": "not_covered",
    "не покрывается": "not_covered",
    "depends": "depends",
    "зависит": "depends",
    "no_data": "no_data",
    "нет данных": "no_data",
}

_BOOL_MAP: dict[str, bool] = {
    "да": True,
    "true": True,
    "yes": True,
    "1": True,
    "нет": False,
    "false": False,
    "no": False,
    "0": False,
}

_EXCLUSION_KINDS = {"запрет", "exclusion"}
_IGNORED_GOLD_FILES = {"exclusions_template.csv", "scenarios.csv"}


def _parse_facts(raw: str | None) -> dict[str, bool]:
    facts: dict[str, bool] = {}
    for item in (raw or "").split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Некорректный формат факта: {part!r}")
        key, value = part.split("=", 1)
        val_norm = value.strip().lower()
        if val_norm not in _BOOL_MAP:
            raise ValueError(f"Неизвестное значение факта {key.strip()}: {value!r}")
        facts[key.strip()] = _BOOL_MAP[val_norm]
    return facts


def _normalize_verdict(raw: str) -> str:
    norm = raw.strip().lower()
    if norm not in _VERDICT_MAP:
        raise ValueError(f"Неизвестный вердикт в разметке: {raw!r}")
    return _VERDICT_MAP[norm]


def _read_csv_rows(path: pathlib.Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def evaluate_scenarios(
    model: PolicyModel,
    scenarios_path: str | pathlib.Path,
) -> dict[str, Any]:
    """Считает долю ситуаций из `scenarios.csv`, где совпал вердикт и найден пункт-основание."""
    rows = _read_csv_rows(pathlib.Path(scenarios_path))
    matched = 0
    mismatches: list[dict[str, Any]] = []

    for row in rows:
        case_id = (row.get("case_id") or "").strip()
        event = (row.get("event") or "").strip()
        expected_verdict = _normalize_verdict(row.get("expected_verdict") or "")
        expected_clause = (row.get("clause_id") or "").strip()
        facts = _parse_facts(row.get("facts"))
        raw_loss = (row.get("loss_rub") or "").strip()
        loss_rub = float(raw_loss) if raw_loss else None

        got = engine.evaluate(model, event, facts, loss_rub)
        actual_verdict = got["verdict"]
        actual_clauses = sorted({str(c.get("clause_id") or "").strip() for c in got.get("citations", []) if c.get("clause_id")})

        verdict_ok = actual_verdict == expected_verdict
        if expected_clause in ("", "-", "—"):
            clause_ok = expected_verdict == "no_data"
        else:
            clause_ok = expected_clause in actual_clauses

        if verdict_ok and clause_ok:
            matched += 1
        else:
            if not verdict_ok and not clause_ok:
                reason = "verdict_and_clause_mismatch"
            elif not verdict_ok:
                reason = "verdict_mismatch"
            else:
                reason = "clause_mismatch"
            mismatches.append({
                "case_id": case_id,
                "event": event,
                "expected_verdict": expected_verdict,
                "actual_verdict": actual_verdict,
                "expected_clause": expected_clause,
                "actual_clauses": actual_clauses,
                "reason": reason,
            })

    total = len(rows)
    return {
        "total": total,
        "matched": matched,
        "accuracy": (matched / total) if total else 0.0,
        "mismatches": mismatches,
    }


def _collect_gold_files(gold_path: pathlib.Path) -> list[pathlib.Path]:
    if not gold_path.exists():
        return []
    if gold_path.is_file():
        return [gold_path]
    return sorted(
        p for p in gold_path.glob("*.csv")
        if p.name not in _IGNORED_GOLD_FILES
    )


def evaluate_exclusions(
    model: PolicyModel,
    gold_path: str | pathlib.Path = pathlib.Path("data") / "gold",
    *,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Считает precision и recall извлечения исключений по номерам пунктов против разметки `data/gold`."""
    files = _collect_gold_files(pathlib.Path(gold_path))
    gold_rows: list[dict[str, str]] = []
    for file_path in files:
        for row in _read_csv_rows(file_path):
            kind = (row.get("kind") or "").strip().lower()
            clause_id = (row.get("clause_id") or "").strip()
            if kind in _EXCLUSION_KINDS and clause_id:
                gold_rows.append(row)

    exclusion_rules = [r for r in model.rules if r.kind == "exclusion"]
    if doc_id is not None:
        gold_rows = [r for r in gold_rows if (r.get("doc_id") or "").strip() == doc_id]
        exclusion_rules = [r for r in exclusion_rules if r.source.doc_id == doc_id]
    else:
        gold_docs = {(r.get("doc_id") or "").strip() for r in gold_rows if (r.get("doc_id") or "").strip()}
        pred_docs = {r.source.doc_id for r in exclusion_rules}
        overlap = gold_docs & pred_docs
        if overlap:
            gold_rows = [r for r in gold_rows if (r.get("doc_id") or "").strip() in overlap]
            exclusion_rules = [r for r in exclusion_rules if r.source.doc_id in overlap]

    predicted = {r.source.clause_id.strip() for r in exclusion_rules if r.source.clause_id.strip()}
    gold = {(r.get("clause_id") or "").strip() for r in gold_rows}

    tp = len(predicted & gold)
    precision = (tp / len(predicted)) if predicted else (1.0 if not gold else 0.0)
    recall = (tp / len(gold)) if gold else (1.0 if not predicted else 0.0)

    false_positives = sorted(predicted - gold)
    false_negatives = sorted(gold - predicted)
    mismatches = (
        [{"type": "false_positive", "clause_id": cid} for cid in false_positives]
        + [{"type": "false_negative", "clause_id": cid} for cid in false_negatives]
    )

    return {
        "tp": tp,
        "predicted_count": len(predicted),
        "gold_count": len(gold),
        "precision": precision,
        "recall": recall,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "mismatches": mismatches,
    }


def compute_metrics(
    model: PolicyModel,
    *,
    scenarios_path: str | pathlib.Path = pathlib.Path("data") / "gold" / "scenarios.csv",
    gold_path: str | pathlib.Path = pathlib.Path("data") / "gold",
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Считает обе метрики и объединяет расхождения."""
    return {
        "scenarios": evaluate_scenarios(model, scenarios_path),
        "exclusions": evaluate_exclusions(model, gold_path, doc_id=doc_id),
    }


def format_report(report: dict[str, Any]) -> str:
    sc = report["scenarios"]
    ex = report["exclusions"]
    lines = [
        f"Сценарии: {sc['matched']}/{sc['total']} ({sc['accuracy']:.2%})",
        f"Исключения: precision={ex['precision']:.2%} ({ex['tp']}/{ex['predicted_count']}), "
        f"recall={ex['recall']:.2%} ({ex['tp']}/{ex['gold_count']})",
    ]
    if not sc["mismatches"] and not ex["mismatches"]:
        lines.append("Расхождения: нет")
    else:
        lines.append("Расхождения:")
        for m in sc["mismatches"]:
            lines.append(
                f"  [scenario] {m['case_id']} ({m['event']}): "
                f"ожидалось {m['expected_verdict']} / п. {m['expected_clause']}, "
                f"получено {m['actual_verdict']} / пункты {m['actual_clauses']} ({m['reason']})"
            )
        for m in ex["mismatches"]:
            label = "лишний" if m["type"] == "false_positive" else "пропущен"
            lines.append(f"  [exclusion] {label}: п. {m['clause_id']}")
    return "\n".join(lines)


def _default_scenarios_path() -> pathlib.Path:
    synthetic_path = pathlib.Path("data") / "synthetic" / "scenarios.csv"
    if synthetic_path.exists():
        return synthetic_path
    return pathlib.Path("data") / "gold" / "scenarios.csv"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Подсчёт метрик сценариев и исключений КАСКО")
    parser.add_argument("--policy", type=pathlib.Path, help="Путь к JSON PolicyModel")
    parser.add_argument("--demo", type=pathlib.Path, default=pipeline.DEFAULT_DEMO_DIR,
                        help="Папка с демо-данными для pipeline.analyze (по умолчанию demo_data/severpolis)")
    parser.add_argument("--scenarios", type=pathlib.Path, default=None,
                        help="Путь к scenarios.csv")
    parser.add_argument("--gold", type=pathlib.Path, default=pathlib.Path("data") / "gold",
                        help="Путь к файлу или папке data/gold")
    parser.add_argument("--doc-id", default=None, help="Необязательный фильтр doc_id для разметки исключений")
    args = parser.parse_args(argv)

    if args.policy is not None:
        model = PolicyModel.model_validate_json(args.policy.read_text(encoding="utf-8"))
    else:
        model = pipeline.analyze(args.demo)["policy"]

    scenarios_path = args.scenarios if args.scenarios is not None else _default_scenarios_path()
    report = compute_metrics(
        model,
        scenarios_path=scenarios_path,
        gold_path=args.gold,
        doc_id=args.doc_id,
    )
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

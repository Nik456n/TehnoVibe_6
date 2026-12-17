"""Подсчёт метрик качества: совпадение сценариев «а если…» и точность/полнота исключений.

Исключения сверяем с разметкой `data/gold` ПО ЦИТАТАМ, а не по номерам пунктов: у разметки и у
разбора PDF разный стиль номеров («п. 4.4.1 пп. "в"» и «4.4.1 п.2»), а цитата — это текст документа.
Две цитаты считаются одной, если после нормализации (регистр, «ё», кавычки, переносы, дефисы)
одна целиком входит в другую или не меньше 80% слов короткой по порядку встречаются в длинной.

Точность считается только по разделам, которые размечены в gold: исключения из неразмеченных
разделов не оцениваются (их число выводится отдельно), иначе верные правила считались бы ошибками.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import pathlib
import re
import sys
import unicodedata
from typing import Any

import assemble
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
_CARVE_BACK_KINDS = {"оговорка", "carve_back"}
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


_EMPTY_CLAUSE = ("", "-", "—")


def _strip_clause_marker(clause_id: str) -> str:
    return re.sub(r"^(?:п|ст)\.\s*", "", clause_id.strip(), flags=re.IGNORECASE)


def _clause_matches(expected: str, actual: str) -> bool:
    """Номер из разметки совпал с номером пункта-основания.

    Подпункт считается тем же пунктом: ожидаем «4.4.1», получили «4.4.1 п.2» — верно.
    «4.4.1» и «4.4.10» — разные пункты.
    """
    exp = _strip_clause_marker(expected)
    act = _strip_clause_marker(actual)
    if not exp or not act:
        return False
    return act == exp or act.startswith(exp + " ") or exp.startswith(act + " ")


def evaluate_scenarios(
    model: PolicyModel,
    scenarios_path: str | pathlib.Path,
    *,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Считает долю ситуаций из `scenarios.csv`, где совпал вердикт и найден пункт-основание.

    С `doc_id` берутся только сценарии этого документа. Строка с ошибкой (неизвестный факт или
    вердикт) не роняет подсчёт, а считается несовпавшей с причиной `invalid_row`.
    """
    rows = _read_csv_rows(pathlib.Path(scenarios_path))
    if doc_id is not None:
        rows = [r for r in rows if (r.get("doc_id") or "").strip() == doc_id]
    matched = 0
    mismatches: list[dict[str, Any]] = []

    for row in rows:
        case_id = (row.get("case_id") or "").strip()
        event = (row.get("event") or "").strip()
        expected_clause = (row.get("clause_id") or "").strip()
        try:
            expected_verdict = _normalize_verdict(row.get("expected_verdict") or "")
            facts = _parse_facts(row.get("facts"))
            raw_loss = (row.get("loss_rub") or "").strip()
            loss_rub = float(raw_loss) if raw_loss else None
            got = engine.evaluate(model, event, facts, loss_rub)
        except ValueError as exc:
            mismatches.append({
                "case_id": case_id,
                "event": event,
                "expected_verdict": (row.get("expected_verdict") or "").strip(),
                "actual_verdict": None,
                "expected_clause": expected_clause,
                "actual_clauses": [],
                "reason": "invalid_row",
                "error": str(exc),
            })
            continue

        actual_verdict = got["verdict"]
        actual_clauses = sorted({
            str(c.get("clause_id") or "").strip()
            for c in got.get("citations", [])
            if c.get("clause_id")
        })

        verdict_ok = actual_verdict == expected_verdict
        if expected_clause in _EMPTY_CLAUSE:
            clause_ok = expected_verdict == "no_data"
        else:
            clause_ok = any(_clause_matches(expected_clause, a) for a in actual_clauses)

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


def _read_gold_rows(gold_path: str | pathlib.Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for file_path in _collect_gold_files(pathlib.Path(gold_path)):
        rows.extend(_read_csv_rows(file_path))
    return rows


# ---------- сверка по цитатам ----------

_QUOTE_MARKS = re.compile("[«»\"'“”„‘’`´]")
_HYPHEN_BREAK = re.compile(r"(\w)[-‐‑–]\s+(\w)")
_MIN_FUZZY_WORDS = 4
_FUZZY_SHARE = 0.8


def _quote_words(text: str) -> tuple[str, ...]:
    norm = unicodedata.normalize("NFKC", text).replace("\u00ad", "").lower().replace("ё", "е")
    norm = _QUOTE_MARKS.sub("", norm)
    norm = _HYPHEN_BREAK.sub(r"\1-\2", norm)
    return tuple(re.findall(r"\w+", norm))


def _contains_run(long: tuple[str, ...], short: tuple[str, ...]) -> bool:
    n = len(short)
    return any(long[i:i + n] == short for i in range(len(long) - n + 1))


def quotes_match(a: str, b: str) -> bool:
    """Одна и та же норма в двух записях. Подробности правил — в шапке файла."""
    wa, wb = _quote_words(a), _quote_words(b)
    if not wa or not wb:
        return False
    short, long = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    if _contains_run(long, short):
        return True
    if len(short) < _MIN_FUZZY_WORDS:
        return False
    blocks = difflib.SequenceMatcher(None, short, long, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(short) >= _FUZZY_SHARE


def _section_of(clause_id: str) -> str | None:
    """Раздел верхнего уровня: первое число в номере («п. 4.4.1 пп.», «4.4.1 п.2», «ст.21 п.1»)."""
    found = re.search(r"\d+", clause_id or "")
    return found.group(0) if found else None


def _short(text: str, limit: int = 90) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _match_quotes(
    predicted: list[tuple[str, str]],
    gold: list[tuple[str, str]],
) -> tuple[list[bool], list[bool]]:
    """Для каждого предсказанного и каждого размеченного пункта: нашёлся ли пара."""
    pred_hit = [False] * len(predicted)
    gold_hit = [False] * len(gold)
    for i, (_, pq) in enumerate(predicted):
        for j, (_, gq) in enumerate(gold):
            if quotes_match(pq, gq):
                pred_hit[i] = True
                gold_hit[j] = True
    return pred_hit, gold_hit


def _dedupe_by_quote(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, ...]] = set()
    unique: list[tuple[str, str]] = []
    for clause_id, quote in items:
        key = _quote_words(quote)
        if key and key not in seen:
            seen.add(key)
            unique.append((clause_id, quote))
    return unique


def _evaluate_by_quotes(
    model: PolicyModel,
    gold_rows: list[dict[str, str]],
    *,
    rule_kind: str,
    gold_kinds: set[str],
    other_gold_kinds: set[str],
    doc_id: str | None,
) -> dict[str, Any]:
    gold_in_doc = [r for r in gold_rows if (r.get("quote") or "").strip()]
    if doc_id is not None:
        gold_in_doc = [r for r in gold_in_doc if (r.get("doc_id") or "").strip() == doc_id]
    rules = [r for r in model.rules if r.kind == rule_kind]
    if doc_id is not None:
        rules = [r for r in rules if r.source.doc_id == doc_id]

    gold_docs = {(r.get("doc_id") or "").strip() for r in gold_in_doc}
    pred_docs = {r.source.doc_id for r in rules}
    if doc_id is None:
        common = gold_docs & {r.source.doc_id for r in model.rules}
        if not common:
            return {"no_common_docs": True, "gold_docs": sorted(gold_docs - {""})}
        gold_in_doc = [r for r in gold_in_doc if (r.get("doc_id") or "").strip() in common]
        rules = [r for r in rules if r.source.doc_id in common]

    gold_main = [r for r in gold_in_doc if (r.get("kind") or "").strip().lower() in gold_kinds]
    gold_other = [r for r in gold_in_doc if (r.get("kind") or "").strip().lower() in other_gold_kinds]
    if doc_id is not None and not gold_in_doc:
        return {"no_common_docs": True, "gold_docs": []}

    # Разделы, которые размечены: остальное не оцениваем.
    sections = {_section_of(r.get("clause_id") or "") for r in gold_in_doc} - {None}
    in_scope = [r for r in rules if _section_of(r.source.clause_id) in sections or _section_of(r.source.clause_id) is None]
    out_of_scope = len(rules) - len(in_scope)

    predicted = _dedupe_by_quote([(r.source.clause_id, r.source.quote) for r in in_scope])
    gold = [((r.get("clause_id") or "").strip(), r["quote"]) for r in gold_main]
    gold_wrong_kind = [((r.get("clause_id") or "").strip(), r["quote"]) for r in gold_other]

    pred_hit, gold_hit = _match_quotes(predicted, gold)
    wrong_kind_hit, _ = _match_quotes(predicted, gold_wrong_kind)

    tp_pred = sum(pred_hit)
    tp_gold = sum(gold_hit)
    precision = (tp_pred / len(predicted)) if predicted else (1.0 if not gold else 0.0)
    recall = (tp_gold / len(gold)) if gold else (1.0 if not predicted else 0.0)

    mismatches: list[dict[str, Any]] = []
    for (cid, quote), hit, wrong in zip(predicted, pred_hit, wrong_kind_hit):
        if not hit:
            item = {"type": "false_positive", "clause_id": cid, "quote": _short(quote)}
            if wrong:
                item["note"] = "в разметке это другой вид пункта (оговорка/запрет)"
            mismatches.append(item)
    for (cid, quote), hit in zip(gold, gold_hit):
        if not hit:
            mismatches.append({"type": "false_negative", "clause_id": cid, "quote": _short(quote)})

    return {
        "no_common_docs": False,
        "tp": tp_pred,
        "tp_predicted": tp_pred,
        "tp_gold": tp_gold,
        "predicted_count": len(predicted),
        "gold_count": len(gold),
        "precision": precision,
        "recall": recall,
        "out_of_scope": out_of_scope,
        "false_positives": sorted({m["clause_id"] for m in mismatches if m["type"] == "false_positive"}),
        "false_negatives": sorted({m["clause_id"] for m in mismatches if m["type"] == "false_negative"}),
        "mismatches": mismatches,
    }


def evaluate_exclusions(
    model: PolicyModel,
    gold_path: str | pathlib.Path = pathlib.Path("data") / "gold",
    *,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Точность и полнота извлечения исключений против разметки `data/gold` (сверка по цитатам).

    Без `doc_id` берутся документы, которые есть и в разметке, и в модели. Если общих нет,
    в ответе `no_common_docs=True` (а не нулевая точность).
    """
    return _evaluate_by_quotes(
        model,
        _read_gold_rows(gold_path),
        rule_kind="exclusion",
        gold_kinds=_EXCLUSION_KINDS,
        other_gold_kinds=_CARVE_BACK_KINDS,
        doc_id=doc_id,
    )


def evaluate_carve_backs(
    model: PolicyModel,
    gold_path: str | pathlib.Path = pathlib.Path("data") / "gold",
    *,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """То же для оговорок («за исключением…»). В метрики кейса не входит, нужна для диагностики."""
    return _evaluate_by_quotes(
        model,
        _read_gold_rows(gold_path),
        rule_kind="carve_back",
        gold_kinds=_CARVE_BACK_KINDS,
        other_gold_kinds=_EXCLUSION_KINDS,
        doc_id=doc_id,
    )


def compute_metrics(
    model: PolicyModel,
    *,
    scenarios_path: str | pathlib.Path = pathlib.Path("data") / "gold" / "scenarios.csv",
    gold_path: str | pathlib.Path = pathlib.Path("data") / "gold",
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Считает обе метрики и объединяет расхождения."""
    return {
        "scenarios": evaluate_scenarios(model, scenarios_path, doc_id=doc_id),
        "exclusions": evaluate_exclusions(model, gold_path, doc_id=doc_id),
        "carve_backs": evaluate_carve_backs(model, gold_path, doc_id=doc_id),
    }


def _exclusion_line(ex: dict[str, Any]) -> str:
    if ex.get("no_common_docs"):
        return "Исключения: нет общих документов с разметкой, точность не считалась"
    line = (
        f"Исключения: precision={ex['precision']:.2%} ({ex['tp_predicted']}/{ex['predicted_count']}), "
        f"recall={ex['recall']:.2%} ({ex['tp_gold']}/{ex['gold_count']})"
    )
    if ex["out_of_scope"]:
        line += f"; вне размеченных разделов, не оценивались: {ex['out_of_scope']}"
    return line


def _mismatch_lines(sc: dict[str, Any], ex: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for m in sc["mismatches"]:
        if m["reason"] == "invalid_row":
            lines.append(f"  [scenario] {m['case_id']}: строка не разобрана ({m['error']})")
            continue
        lines.append(
            f"  [scenario] {m['case_id']} ({m['event']}): "
            f"ожидалось {m['expected_verdict']} / п. {m['expected_clause']}, "
            f"получено {m['actual_verdict']} / пункты {m['actual_clauses']} ({m['reason']})"
        )
    if not ex.get("no_common_docs"):
        for m in ex["mismatches"]:
            label = "лишний" if m["type"] == "false_positive" else "пропущен"
            note = f" ({m['note']})" if m.get("note") else ""
            lines.append(f"  [exclusion] {label}: п. {m['clause_id']} «{m['quote']}»{note}")
    return lines


def format_report(report: dict[str, Any]) -> str:
    sc = report["scenarios"]
    ex = report["exclusions"]
    lines = [
        f"Сценарии: {sc['matched']}/{sc['total']} ({sc['accuracy']:.2%})",
        _exclusion_line(ex),
    ]
    details = _mismatch_lines(sc, ex)
    if not details:
        lines.append("Расхождения: нет")
    else:
        lines.append("Расхождения:")
        lines.extend(details)
    return "\n".join(lines)


# ---------- прогон по папке с карточками (финальный замер) ----------

def _load_roles(sources_path: pathlib.Path) -> dict[str, str]:
    roles: dict[str, str] = {}
    for row in _read_csv_rows(sources_path):
        doc = (row.get("doc_id") or "").strip()
        if doc:
            roles[doc] = (row.get("role") or "").strip() or "?"
    return roles


def apply_client_terms(model: PolicyModel, folder: str | pathlib.Path) -> PolicyModel | None:
    """Добавляет к карточке из правил параметры учебного полиса клиента: риски, сумму, франшизы.

    Карточка из `extract.py` собрана только из правил, в ней нет списка выбранных рисков, и движок
    на любой сценарий отвечает «нет данных». Параметры берутся из `<folder>/policy_terms.json` вместе
    с пунктами листа полиса `policy_clauses.json` (цитаты при сборке проверяются). Правила остаются
    теми, что извлекла нейросеть. Нет папки или параметров: возвращает None.
    """
    try:
        documents, terms = pipeline.load_folder(folder)
    except FileNotFoundError:
        return None
    if not terms:
        return None
    holder = assemble.assemble([d for d in documents if d["doc_role"] == "policy"], policy_terms=terms)["policy"]
    return model.model_copy(update={
        "selected_events": holder.selected_events,
        "selected_events_source": holder.selected_events_source,
        "sum_insured_rub": holder.sum_insured_rub,
        "sum_is_aggregate": holder.sum_is_aggregate,
        "deductibles": holder.deductibles,
        "payout_blocked": holder.payout_blocked,
    })


def evaluate_directory(
    policy_dir: str | pathlib.Path,
    *,
    gold_path: str | pathlib.Path = pathlib.Path("data") / "gold",
    scenarios_path: str | pathlib.Path = pathlib.Path("data") / "gold" / "scenarios.csv",
    sources_path: str | pathlib.Path = pathlib.Path("data") / "sources.csv",
    terms_dir: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """По каждому документу из разметки берёт карточку `<policy_dir>/<doc_id>.json` и считает метрики.

    С `terms_dir` сценарии считаются на правилах из карточки плюс параметры учебного полиса из
    `<terms_dir>/<doc_id>/` (см. `apply_client_terms`); исключения считаются по карточке как есть.
    """
    policy_dir = pathlib.Path(policy_dir)
    gold_rows = _read_gold_rows(gold_path)
    doc_ids = sorted({(r.get("doc_id") or "").strip() for r in gold_rows} - {""})
    roles = _load_roles(pathlib.Path(sources_path))
    docs: list[dict[str, Any]] = []
    for doc_id in doc_ids:
        card = policy_dir / f"{doc_id}.json"
        entry: dict[str, Any] = {"doc_id": doc_id, "role": roles.get(doc_id, "?"), "card": str(card)}
        if not card.exists():
            entry["missing_card"] = True
            docs.append(entry)
            continue
        model = PolicyModel.model_validate_json(card.read_text(encoding="utf-8"))
        entry["exclusions"] = evaluate_exclusions(model, gold_path, doc_id=doc_id)
        entry["carve_backs"] = evaluate_carve_backs(model, gold_path, doc_id=doc_id)
        scenario_model = model
        if terms_dir is not None:
            with_terms = apply_client_terms(model, pathlib.Path(terms_dir) / doc_id)
            entry["terms_applied"] = with_terms is not None
            scenario_model = with_terms if with_terms is not None else model
        entry["scenarios"] = evaluate_scenarios(scenario_model, scenarios_path, doc_id=doc_id)
        docs.append(entry)
    return {"docs": docs}


def _group_totals(entries: list[dict[str, Any]]) -> dict[str, Any]:
    tp_pred = pred = tp_gold = gold = matched = total = 0
    for e in entries:
        ex = e["exclusions"]
        if not ex.get("no_common_docs"):
            tp_pred += ex["tp_predicted"]
            pred += ex["predicted_count"]
            tp_gold += ex["tp_gold"]
            gold += ex["gold_count"]
        matched += e["scenarios"]["matched"]
        total += e["scenarios"]["total"]
    return {
        "docs": len(entries),
        "tp_predicted": tp_pred, "predicted_count": pred,
        "tp_gold": tp_gold, "gold_count": gold,
        "precision": (tp_pred / pred) if pred else None,
        "recall": (tp_gold / gold) if gold else None,
        "scenarios_matched": matched, "scenarios_total": total,
        "scenarios_accuracy": (matched / total) if total else None,
    }


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def format_directory_report(result: dict[str, Any], *, details: bool = False) -> str:
    docs = result["docs"]
    lines = ["Документ                     роль    исключения: точность   полнота     сценарии"]
    ready = [d for d in docs if not d.get("missing_card")]
    for d in docs:
        if d.get("missing_card"):
            lines.append(f"{d['doc_id']:<28} {d['role']:<7} НЕТ КАРТОЧКИ ({d['card']})")
            continue
        ex, sc = d["exclusions"], d["scenarios"]
        if ex.get("no_common_docs"):
            ex_part = "нет разметки"
        else:
            ex_part = (
                f"{_pct(ex['precision']):>4} ({ex['tp_predicted']}/{ex['predicted_count']})   "
                f"{_pct(ex['recall']):>4} ({ex['tp_gold']}/{ex['gold_count']})"
            )
        lines.append(f"{d['doc_id']:<28} {d['role']:<7} {ex_part:<34} {sc['matched']}/{sc['total']}")
    lines.append("")
    for role, title in (("test", "ТЕСТОВЫЕ документы (итоговые цифры)"), ("dev", "Документы разработки (на них настраивали)")):
        group = [d for d in ready if d["role"] == role]
        if not group:
            continue
        t = _group_totals(group)
        lines.append(
            f"{title}: точность исключений {_pct(t['precision'])} ({t['tp_predicted']}/{t['predicted_count']}), "
            f"полнота {_pct(t['recall'])} ({t['tp_gold']}/{t['gold_count']}), "
            f"сценарии {t['scenarios_matched']}/{t['scenarios_total']} ({_pct(t['scenarios_accuracy'])})"
        )
    no_terms = [d["doc_id"] for d in ready if d.get("terms_applied") is False]
    if no_terms:
        lines.append("Нет параметров учебного полиса (риски, сумма, франшиза), сценарии без них дают «нет данных»: "
                     + ", ".join(no_terms))
    if details:
        for d in ready:
            lines.append("")
            lines.append(f"--- {d['doc_id']}")
            body = _mismatch_lines(d["scenarios"], d["exclusions"])
            lines.extend(body or ["  расхождений нет"])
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
    parser.add_argument("--policy", type=pathlib.Path, help="Путь к JSON PolicyModel одного документа")
    parser.add_argument("--policy-dir", type=pathlib.Path,
                        help="Папка с карточками <doc_id>.json: метрики по каждому документу из разметки и итоги по ролям")
    parser.add_argument("--demo", type=pathlib.Path, default=pipeline.DEFAULT_DEMO_DIR,
                        help="Папка с демо-данными для pipeline.analyze (по умолчанию demo_data/severpolis)")
    parser.add_argument("--scenarios", type=pathlib.Path, default=None,
                        help="Путь к scenarios.csv")
    parser.add_argument("--gold", type=pathlib.Path, default=pathlib.Path("data") / "gold",
                        help="Путь к файлу или папке data/gold")
    parser.add_argument("--sources", type=pathlib.Path, default=pathlib.Path("data") / "sources.csv",
                        help="Путь к data/sources.csv (роли документов: dev/test) для режима --policy-dir")
    parser.add_argument("--doc-id", default=None, help="Необязательный фильтр doc_id для разметки и сценариев")
    parser.add_argument("--terms-dir", type=pathlib.Path, default=None,
                        help="Папка demo_data: в режиме --policy-dir сценарии считаются на правилах из карточки "
                             "и параметрах учебного полиса из <папка>/<doc_id>/ (риски, сумма, франшиза)")
    parser.add_argument("--details", action="store_true", help="В режиме --policy-dir показать все расхождения")
    args = parser.parse_args(argv)

    if args.policy_dir is not None:
        scenarios_path = args.scenarios if args.scenarios is not None else pathlib.Path("data") / "gold" / "scenarios.csv"
        result = evaluate_directory(
            args.policy_dir,
            gold_path=args.gold,
            scenarios_path=scenarios_path,
            sources_path=args.sources,
            terms_dir=args.terms_dir,
        )
        print(format_directory_report(result, details=args.details))
        return 0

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

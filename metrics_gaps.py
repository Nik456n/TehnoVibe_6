"""Полнота поиска пробелов: сколько пробелов из эталона видны покупателю и сколько вынесено отдельными предупреждениями.

Эталон: таблицы в `data/gold/gaps_protocol.md` (по каждому документу 5 событий и 4 колонки). Пробелом считается
ячейка колонок «Исключения», «Оговорки», «Лимит или франшиза» со статусом `не покрыто` или `с условием`.
Правила сопоставления описаны в разделе 3 протокола; здесь они записаны кодом.

Считаем три числа на документ (всё по сохранённым карточкам, без сети и без нейросети):

* «в тексте» (прогон А): в разборе «Простыми словами» (`explain.py`) по событию есть пункт того же типа с номером пункта;
* «аудитором» (отдельные предупреждения): проверка во вкладке «Пробелы в покрытии» (`gaps.py`) со статусом
  «Обратите внимание» по таблице соответствия из протокола;
* «вместе» (прогон Б): хотя бы одно из двух.

Запуск (карточки `<doc_id>.json` лежат в `reports/`, это результат `extract.py`, в Git они не попадают):

    python metrics_gaps.py --protocol data/gold/gaps_protocol.md --policy-dir reports --terms-dir demo_data
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Any

import explain
import gaps
import metrics
from schema import PolicyModel

EVENTS = ["road_accident", "theft", "fire", "natural", "third_party"]  # порядок строк в протоколе
# Колонки протокола, где ищем пробелы (колонка «Покрывается» сюда не входит).
COLUMNS = ["exclusions", "carve_backs", "deductible"]
GAP_STATES = {"не покрыто", "с условием"}

# Таблица соответствия из раздела 3 протокола: какая проверка аудитора отвечает за ячейку.
_AUDITOR_CHECK = {
    ("exclusions", "road_accident"): "unlisted_driver",
    ("exclusions", "theft"): "keys_robbery",
}
for _event in EVENTS:
    _AUDITOR_CHECK[("carve_backs", _event)] = "certificate"
    _AUDITOR_CHECK[("deductible", _event)] = "deductible"


def parse_protocol(text: str) -> dict[str, list[dict[str, str | None]]]:
    """Достаёт из протокола таблицы эталона: `{doc_id: [строка по событию, ...]}`.

    Строка: `{"exclusions": статус, "carve_backs": статус, "deductible": статус}`; статус берётся из первого
    выделенного кодом значения в ячейке (`не покрыто` / `с условием` → пробел).
    """
    docs: dict[str, list[dict[str, str | None]]] = {}
    current: str | None = None
    for line in text.splitlines():
        header = re.match(r"### 2\.\d\. .*?\(`([a-z0-9_\-]+)`\)", line)
        if header:
            current = header.group(1)
            docs[current] = []
            continue
        if current and line.startswith("| **") and line.count("|") >= 6:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]

            def status(cell: str) -> str | None:
                found = re.findall(r"`([^`]+)`", cell)
                return found[0] if found else None

            # cells[0] — название события, cells[1] — «Покрывается», дальше три колонки с пробелами
            docs[current].append(dict(zip(COLUMNS, (status(c) for c in cells[2:5]))))
    return docs


def shown_in_text(model: PolicyModel) -> dict[str, dict[str, bool]]:
    """Прогон А: что видно в разборе «Простыми словами», по событию и колонке протокола."""
    ex = explain.explain(model)
    deductible_ok = any(
        d.get("found") and d.get("clause_id") and d.get("clause_id") != "user" for d in ex.get("deductibles", [])
    )
    events = ex.get("events", [])
    blocks = {e["event"]: e for e in events} if isinstance(events, list) else dict(events)
    out: dict[str, dict[str, bool]] = {}
    for code in EVENTS:
        block = blocks.get(code, {})
        exclusion = any(p.get("found") and p.get("clause_id") for p in block.get("when_not_covered", []))
        covered_with_condition = any(
            p.get("found") and " если " in p.get("text", "") for p in block.get("when_covered", [])
        )
        carve_back = bool(block.get("carve_backs")) or bool(block.get("check_yourself")) or covered_with_condition
        out[code] = {"exclusions": exclusion, "carve_backs": carve_back, "deductible": deductible_ok}
    return out


def flagged_by_auditor(model: PolicyModel) -> dict[str, dict[str, bool]]:
    """Что вынесено во вкладке «Пробелы в покрытии» со статусом «Обратите внимание», по событию и колонке."""
    status = {item["id"]: item["status"] for item in gaps.find_gaps(model)}
    return {
        code: {col: status.get(_AUDITOR_CHECK.get((col, code), ""), "") == "gap" for col in COLUMNS}
        for code in EVENTS
    }


def evaluate_model(model: PolicyModel, rows: list[dict[str, str | None]]) -> dict[str, Any]:
    """Считает пробелы эталона одного документа: всего, видны в тексте, вынесены аудитором, найдены вместе."""
    text = shown_in_text(model)
    audit = flagged_by_auditor(model)
    total = in_text = by_auditor = together = 0
    for event, row in zip(EVENTS, rows):
        for col in COLUMNS:
            if row.get(col) not in GAP_STATES:
                continue
            total += 1
            in_text += text[event][col]
            by_auditor += audit[event][col]
            together += text[event][col] or audit[event][col]
    return {"gaps": total, "in_text": in_text, "by_auditor": by_auditor, "together": together}


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "—"


def evaluate_directory(
    protocol_path: str | pathlib.Path,
    policy_dir: str | pathlib.Path,
    *,
    sources_path: str | pathlib.Path = pathlib.Path("data") / "sources.csv",
    terms_dir: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """По каждому документу из протокола берёт карточку `<policy_dir>/<doc_id>.json` и считает пробелы."""
    protocol = parse_protocol(pathlib.Path(protocol_path).read_text(encoding="utf-8"))
    roles = metrics._load_roles(pathlib.Path(sources_path))
    docs: list[dict[str, Any]] = []
    for doc_id, rows in protocol.items():
        entry: dict[str, Any] = {"doc_id": doc_id, "role": roles.get(doc_id, "?")}
        card = pathlib.Path(policy_dir) / f"{doc_id}.json"
        if not card.exists():
            entry["missing_card"] = True
            docs.append(entry)
            continue
        model = PolicyModel.model_validate_json(card.read_text(encoding="utf-8"))
        entry["terms_applied"] = False
        if terms_dir is not None:
            with_terms = metrics.apply_client_terms(model, pathlib.Path(terms_dir) / doc_id)
            entry["terms_applied"] = with_terms is not None
            model = with_terms if with_terms is not None else model
        entry.update(evaluate_model(model, rows))
        docs.append(entry)
    return {"docs": docs}


def totals(docs: list[dict[str, Any]], role: str) -> dict[str, int]:
    """Суммы по документам роли (`test` — итоговые цифры, остальные — документы разработки)."""
    chosen = [d for d in docs if not d.get("missing_card") and (d["role"] == "test") == (role == "test")]
    return {key: sum(d[key] for d in chosen) for key in ("gaps", "in_text", "by_auditor", "together")}


def format_report(result: dict[str, Any], *, terms_given: bool = True) -> str:
    docs = result["docs"]
    lines = ["Документ                     роль    пробелов   в «Простыми словами»   вынесено аудитором   вместе"]
    for d in docs:
        if d.get("missing_card"):
            lines.append(f"{d['doc_id']:<28} {d['role']:<7} нет карточки")
            continue
        n = d["gaps"]
        note = "" if d["terms_applied"] or not terms_given else "   (нет параметров учебного полиса: франшизу и риски не видно)"
        lines.append(
            f"{d['doc_id']:<28} {d['role']:<7} {n:>8}   "
            f"{d['in_text']:>2} ({_pct(d['in_text'], n):>4})          "
            f"{d['by_auditor']:>2} ({_pct(d['by_auditor'], n):>4})        "
            f"{d['together']:>2} ({_pct(d['together'], n):>4})" + note
        )
    lines.append("")
    for role, title in (("test", "ТЕСТОВЫЕ документы (итоговые цифры)"), ("dev", "Документы разработки (на них настраивали)")):
        t = totals(docs, role)
        n = t["gaps"]
        if not n:
            lines.append(f"{title}: нет данных")
            continue
        lines.append(
            f"{title}: пробелов {n}; в «Простыми словами» {t['in_text']} ({_pct(t['in_text'], n)}); "
            f"вынесено аудитором {t['by_auditor']} ({_pct(t['by_auditor'], n)}); вместе {t['together']} ({_pct(t['together'], n)})"
        )
        if role == "test" and t["in_text"]:
            # формулы раздела 4 протокола: полнота прогона А (только текст) и прогона Б (текст и аудитор)
            gain = 100 * (t["together"] - t["in_text"]) / t["in_text"]
            points = 100 * (t["together"] - t["in_text"]) / n
            lines.append(f"Прирост полноты (прогон Б к А, формулы протокола): {gain:.0f}% относительно, {points:.0f} п.п. абсолютно")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Полнота поиска пробелов по эталону data/gold/gaps_protocol.md")
    parser.add_argument("--protocol", type=pathlib.Path, default=pathlib.Path("data") / "gold" / "gaps_protocol.md",
                        help="Протокол с таблицами эталона")
    parser.add_argument("--policy-dir", type=pathlib.Path, required=True,
                        help="Папка с карточками <doc_id>.json (результат extract.py)")
    parser.add_argument("--sources", type=pathlib.Path, default=pathlib.Path("data") / "sources.csv",
                        help="Путь к data/sources.csv (роли документов: dev/test)")
    parser.add_argument("--terms-dir", type=pathlib.Path, default=None,
                        help="Папка demo_data: к карточке добавляются параметры учебного полиса из <папка>/<doc_id>/")
    args = parser.parse_args(argv)
    result = evaluate_directory(args.protocol, args.policy_dir, sources_path=args.sources, terms_dir=args.terms_dir)
    print(format_report(result, terms_given=args.terms_dir is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

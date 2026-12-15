"""Парсер PDF-документов страхования КАСКО на базе PyMuPDF (без нейросети).

Разбивает PDF на пункты формата:
    {"clause_id", "parent_id", "title", "text", "page", "refs"}
Убирает повторяющиеся колонтитулы, номера страниц и оглавление, склеивает пункты,
переходящие на следующую страницу, и поддерживает нумерацию видов `5.2.3`
и `ст.21 п.1` / `ст.21.1 п.1`.

Запуск из командной строки:
    python pdf_parser.py data/raw/<doc_id>.pdf out/<doc_id>.clauses.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import unicodedata
from collections import Counter
from typing import Any

import pymupdf

_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—]\s*)?(?:(?:стр\.?|страница|page)\s*)?\d{1,4}(?:\s*(?:из|of|/)\s*\d{1,4})?(?:\s*[-–—])?$",
    re.IGNORECASE,
)
_TOC_LINE_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d{1,4}\s*$")

_ANNEX_RE = re.compile(r"^Приложение\s*№?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_RAZDEL_RE = re.compile(r"^(?:[IVXLC]+|\d+)\s+РАЗДЕЛ\.?\s*(.*)$")
_PARAGRAPH_RE = re.compile(r"^§\s*(\d+(?:\.\d+)*)\.?\s*(.*)$")
_ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:\.\d+)*)(?:[\.:]|\s+|$)(.*)$")
_STANDALONE_ARTICLE_WORD_RE = re.compile(r"^Статья$", re.IGNORECASE)
_STANDALONE_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)[\.:]?$")

_ART_SUB_PAREN_RE = re.compile(r"^(\d{1,3})\)\s+(.+)$")
_ART_SUB_DOT_RE = re.compile(r"^([1-9]\d?(?:\.\d{1,2})*)\.\s+([А-ЯЁA-Z«\"(].+)$")

_DOT_STANDALONE_RE = re.compile(r"^([1-9]\d?(?:\.\d+)*)\.$")
_DOT_CLAUSE_RE = re.compile(r"^([1-9]\d?(?:\.\d+)*)\.(?:\s+|(?=[А-ЯЁA-Z«\"]))(.+)$")

_REF_ART_PT_RE = re.compile(
    r"пункт(?:а|е|у|ом|ов|ах|ам|ами|ы)?\s+(\d+(?:\.\d+)*)\s+стать(?:и|е|ю|ей)\s+(\d+(?:\.\d+)*)",
    re.IGNORECASE,
)
_REF_DOT_RE = re.compile(
    r"(?:п\.п\.|пп\.|п\.|пункт(?:а|е|у|ом|ов|ах|ам|ами|ы)?)\s*([1-9]\d?(?:\.\d+)+)",
    re.IGNORECASE,
)
_REF_ART_RE = re.compile(
    r"(?:ст\.|стать(?:я|и|е|ю|ей|ях|ями|ям))\s*([1-9]\d?(?:\.\d+)*)",
    re.IGNORECASE,
)

_SELECT_TITLE_POSITIVE_RE = re.compile(
    r"(?:страхов\w*\s+риск|страхов\w*\s+случа|исключени|не\s+явля\w+\s+страхов"
    r"|не\s*страхов\w*\s+случа"
    r"|основани\w*\s+(?:для\s+)?отказ|освобождени\w*\s+от\s+выплат"
    r"|отказ\w*\s+в\s+(?:страховой\s+)?выплат|застрахованн\w*\s+риск)",
    re.IGNORECASE,
)
_SELECT_TITLE_PROCEDURAL_RE = re.compile(
    r"(?:при\s+наступлении\s+(?:события|страхового\s+случая)|документы,\s+предоставляемые"
    r"|обязанности\s+страхователя\s+при\s+наступлении|взаимоотношения\s+сторон\s+при\s+наступлении)",
    re.IGNORECASE,
)
_SELECT_TEXT_POSITIVE_RE = re.compile(
    r"(?:не\s+явля(?:ется|ются)\s+страхов\w+\s+(?:случа|риск)"
    r"|не\s+подлеж(?:ит|ат)\s+возмещени"
    r"|не\s+возмеща(?:ется|ются)"
    r"|освобождается\s+от\s+выплат"
    r"|вправе\s+отказать\s+в\s+(?:страховой\s+)?выплат"
    r"|не\s+распространяется\s+на\s+случа"
    r"|исключения?\s+из\s+страхов"
    r"|страховыми?\s+(?:риском|рисками|случаем|случаями)\s+(?:является|являются|признаётся|признается|признаются)"
    r"|страховщик\s+обеспечивает\s+страховую\s+защиту)",
    re.IGNORECASE,
)


def _norm_line(line: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", line).replace("\u00ad", "").split())


def _is_page_number_line(line: str) -> bool:
    return bool(_PAGE_NUM_RE.match(line.strip()))


def _detect_running_headers_footers(pages_lines: list[list[str]]) -> tuple[set[str], set[str]]:
    n_pages = len(pages_lines)
    if n_pages < 2:
        return set(), set()

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for lines in pages_lines:
        non_empty = [_norm_line(l) for l in lines if l.strip()]
        if not non_empty:
            continue
        for candidate in set(non_empty[:2]):
            if not _is_page_number_line(candidate):
                top_counts[candidate] += 1
        for candidate in set(non_empty[-2:]):
            if not _is_page_number_line(candidate):
                bottom_counts[candidate] += 1

    threshold = 2 if n_pages == 2 else max(3, int(n_pages * 0.35))
    headers = {text for text, cnt in top_counts.items() if cnt >= threshold}
    footers = {text for text, cnt in bottom_counts.items() if cnt >= threshold}
    return headers, footers


def _clean_page_lines(
    raw_lines: list[str],
    headers: set[str],
    footers: set[str],
) -> list[str]:
    lines = [l.strip() for l in raw_lines if l.strip()]
    if not lines:
        return []

    # Пропускаем страницы оглавления (4 и более строк с отточием и номером страницы).
    toc_hits = sum(1 for l in lines if _TOC_LINE_RE.search(l))
    if toc_hits >= 4:
        return []

    # Срезаем верхние колонтитулы и номера страниц.
    start = 0
    while start < len(lines) and start < 4:
        norm = _norm_line(lines[start])
        if norm in headers or _is_page_number_line(norm):
            start += 1
        else:
            break

    # Срезаем нижние колонтитулы и номера страниц.
    end = len(lines)
    removed_bottom = 0
    while end > start and removed_bottom < 4:
        norm = _norm_line(lines[end - 1])
        if norm in footers or _is_page_number_line(norm):
            end -= 1
            removed_bottom += 1
        else:
            break

    return [l for l in lines[start:end] if not _TOC_LINE_RE.search(l)]


def _extract_refs(text: str, self_id: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def _add(ref: str) -> None:
        if ref and ref != self_id and ref not in seen:
            seen.add(ref)
            found.append(ref)

    for m in _REF_ART_PT_RE.finditer(text):
        _add(f"ст.{m.group(2)} п.{m.group(1)}")
    for m in _REF_DOT_RE.finditer(text):
        _add(m.group(1))
    for m in _REF_ART_RE.finditer(text):
        _add(f"ст.{m.group(1)}")
    return found


def _finalize_clause(raw: dict[str, Any]) -> dict[str, Any]:
    text = "\n".join(raw["text_lines"]).strip()
    clause_id = raw["clause_id"]
    return {
        "clause_id": clause_id,
        "parent_id": raw["parent_id"],
        "title": raw["title"].strip(),
        "text": text,
        "page": raw["page"],
        "refs": _extract_refs(text, clause_id),
    }


def _preprocess_article_lines(page_items: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Склеивает разорванные заголовки вида `Статья` + `77.1.` и `§ 5.` + `Страховой риск`."""
    merged: list[tuple[int, str]] = []
    i = 0
    while i < len(page_items):
        pno, line = page_items[i]
        if _STANDALONE_ARTICLE_WORD_RE.match(line) and i + 1 < len(page_items):
            next_pno, next_line = page_items[i + 1]
            if next_pno == pno and _STANDALONE_NUM_RE.match(next_line.split()[0]):
                merged.append((pno, f"Статья {next_line}"))
                i += 2
                continue
        m_par = _PARAGRAPH_RE.match(line)
        if m_par and not m_par.group(2).strip() and i + 1 < len(page_items):
            next_pno, next_line = page_items[i + 1]
            if (
                next_pno == pno
                and not _ARTICLE_RE.match(next_line)
                and not _PARAGRAPH_RE.match(next_line)
                and not _RAZDEL_RE.match(next_line)
                and not _ANNEX_RE.match(next_line)
            ):
                merged.append((pno, f"§ {m_par.group(1)}. {next_line}"))
                i += 2
                continue
        merged.append((pno, line))
        i += 1
    return merged


def _parse_article_mode(page_items: list[tuple[int, str]]) -> list[dict[str, Any]]:
    items = _preprocess_article_lines(page_items)
    clauses: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_annex: str | None = None
    current_section_title = ""
    current_article_id: str | None = None
    used_sub_ids: set[str] = set()

    def _flush() -> None:
        nonlocal current
        if current is not None:
            fin = _finalize_clause(current)
            if fin["text"]:
                clauses.append(fin)
            current = None

    for pno, line in items:
        m_annex = _ANNEX_RE.match(line)
        if m_annex and len(line) < 90 and (clauses or current is not None):
            _flush()
            current_annex = m_annex.group(1)
            current_article_id = None
            current_section_title = ""
            used_sub_ids = set()
            continue

        m_razdel = _RAZDEL_RE.match(line)
        if m_razdel and len(line) < 120:
            _flush()
            current_article_id = None
            used_sub_ids = set()
            if m_razdel.group(1).strip():
                current_section_title = m_razdel.group(1).strip()
            continue

        m_par = _PARAGRAPH_RE.match(line)
        if m_par and len(line) < 150:
            _flush()
            current_article_id = None
            used_sub_ids = set()
            current_section_title = m_par.group(2).strip()
            continue

        m_art = _ARTICLE_RE.match(line)
        if m_art:
            _flush()
            art_num = m_art.group(1)
            rest = m_art.group(2).strip()
            prefix = f"прил.{current_annex} " if current_annex else ""
            current_article_id = f"{prefix}ст.{art_num}"
            used_sub_ids = set()
            current = {
                "clause_id": current_article_id,
                "parent_id": None,
                "title": current_section_title,
                "text_lines": [rest] if rest else [],
                "page": pno,
            }
            continue

        if current_article_id is not None:
            m_sub = _ART_SUB_PAREN_RE.match(line) or _ART_SUB_DOT_RE.match(line)
            if m_sub:
                sub_num = m_sub.group(1)
                sub_text = m_sub.group(2).strip()
                sub_clause_id = f"{current_article_id} п.{sub_num}"
                if sub_clause_id not in used_sub_ids:
                    _flush()
                    used_sub_ids.add(sub_clause_id)
                    current = {
                        "clause_id": sub_clause_id,
                        "parent_id": current_article_id,
                        "title": current_section_title,
                        "text_lines": [sub_text],
                        "page": pno,
                    }
                    continue

        if current is not None:
            current["text_lines"].append(line)

    _flush()
    return clauses


def _preprocess_dot_lines(page_items: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Склеивает одиночные номера пунктов вида `1.1.` со следующей строкой на той же странице."""
    merged: list[tuple[int, str]] = []
    i = 0
    while i < len(page_items):
        pno, line = page_items[i]
        m_solo = _DOT_STANDALONE_RE.match(line)
        if m_solo and i + 1 < len(page_items):
            next_pno, next_line = page_items[i + 1]
            if next_pno == pno and not _DOT_STANDALONE_RE.match(next_line) and not _DOT_CLAUSE_RE.match(next_line):
                merged.append((pno, f"{m_solo.group(1)}. {next_line}"))
                i += 2
                continue
        merged.append((pno, line))
        i += 1
    return merged


def _is_section_heading_rest(rest: str) -> bool:
    if len(rest) > 110 or rest.endswith((";", ":")):
        return False
    if ". " not in rest and not rest.endswith("."):
        return True
    stripped = rest.rstrip(".")
    letters = [ch for ch in stripped if ch.isalpha()]
    if letters and all(ch.isupper() for ch in letters):
        return True
    if len(stripped) <= 70 and len(stripped.split()) <= 8 and not rest.endswith("."):
        return True
    return False


def _parse_dot_mode(page_items: list[tuple[int, str]]) -> list[dict[str, Any]]:
    items = _preprocess_dot_lines(page_items)
    clauses: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    section_titles: dict[str, str] = {}
    current_annex: str | None = None
    max_top_section = 0
    seen_multilevel = False
    seen_clause_ids: set[str] = set()

    def _flush() -> None:
        nonlocal current
        if current is not None:
            fin = _finalize_clause(current)
            if fin["text"]:
                clauses.append(fin)
                seen_clause_ids.add(fin["clause_id"])
            current = None

    for pno, line in items:
        m_annex = _ANNEX_RE.match(line)
        if m_annex and len(line) < 90 and (clauses or seen_multilevel):
            _flush()
            current_annex = m_annex.group(1)
            section_titles = {}
            max_top_section = 0
            continue

        m_par = _PARAGRAPH_RE.match(line)
        if m_par and len(line) < 150:
            _flush()
            par_num = m_par.group(1).split(".")[0]
            par_title = m_par.group(2).strip()
            if par_title:
                section_titles[par_num] = par_title
            continue

        m_dot = _DOT_CLAUSE_RE.match(line)
        if m_dot:
            raw_num = m_dot.group(1)
            rest = m_dot.group(2).strip()
            parts = raw_num.split(".")
            first_num = int(parts[0])

            # Сброс титульного оглавления без отточия (1..N на стр. 1 без подпунктов),
            # когда далее начинается реальный раздел 1.
            if (
                current_annex is None
                and len(parts) == 1
                and first_num == 1
                and not seen_multilevel
                and max_top_section >= 2
            ):
                clauses.clear()
                seen_clause_ids.clear()
                section_titles.clear()
                current = None
                max_top_section = 0

            prefix = f"прил.{current_annex} " if current_annex else ""
            candidate_id = f"{prefix}{raw_num}"

            # Верхнеуровневый номер раздела не может прыгать назад (например, строки таблицы тарифов 1., 2. в конце).
            is_backwards_top = len(parts) == 1 and first_num <= max_top_section
            is_same_as_current = current is not None and candidate_id == current["clause_id"]
            if (
                first_num <= 99
                and not is_backwards_top
                and not is_same_as_current
                and candidate_id not in seen_clause_ids
            ):
                _flush()
                if len(parts) == 1:
                    max_top_section = first_num
                    parent_id = None
                    if _is_section_heading_rest(rest):
                        section_titles[parts[0]] = rest
                        title = rest
                        text_lines: list[str] = []
                    else:
                        title = section_titles.get(parts[0], "")
                        text_lines = [rest]
                else:
                    seen_multilevel = True
                    if first_num > max_top_section:
                        max_top_section = first_num
                    parent_id = f"{prefix}{'.'.join(parts[:-1])}"
                    title = section_titles.get(parts[0], "")
                    text_lines = [rest]

                current = {
                    "clause_id": candidate_id,
                    "parent_id": parent_id,
                    "title": title,
                    "text_lines": text_lines,
                    "page": pno,
                }
                continue

        if current is not None:
            current["text_lines"].append(line)

    _flush()
    return clauses


def parse(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Читает PDF через PyMuPDF и возвращает список пунктов документа."""
    pdf_path = pathlib.Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF-файл не найден: {pdf_path}")

    with pymupdf.open(pdf_path) as doc:
        raw_pages = [page.get_text("text").splitlines() for page in doc]

    headers, footers = _detect_running_headers_footers(raw_pages)
    page_items: list[tuple[int, str]] = []
    for pno, raw_lines in enumerate(raw_pages, start=1):
        for line in _clean_page_lines(raw_lines, headers, footers):
            page_items.append((pno, line))

    article_hits = sum(1 for _, line in _preprocess_article_lines(page_items) if _ARTICLE_RE.match(line))
    if article_hits >= 3:
        return _parse_article_mode(page_items)
    return _parse_dot_mode(page_items)


def _title_is_relevant(title: str) -> bool:
    if not title:
        return False
    if _SELECT_TITLE_PROCEDURAL_RE.search(title):
        return False
    return bool(_SELECT_TITLE_POSITIVE_RE.search(title))


def select_sections(clauses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Оставляет пункты о страховых рисках и исключениях для передачи в GigaChat."""
    selected_ids: set[str] = set()
    parent_map: dict[str, str | None] = {}

    for clause in clauses:
        cid = str(clause.get("clause_id") or "")
        parent_map[cid] = clause.get("parent_id")
        if cid.startswith("прил."):
            continue
        title = str(clause.get("title") or "")
        text = str(clause.get("text") or "")
        if _title_is_relevant(title) or _SELECT_TEXT_POSITIVE_RE.search(text):
            selected_ids.add(cid)

    # Распространяем отбор от родительских пунктов (например, ст.21 -> ст.21 п.1..15) к дочерним.
    def _has_selected_ancestor(cid: str) -> bool:
        seen: set[str] = set()
        cur = parent_map.get(cid)
        while cur and cur not in seen:
            if cur in selected_ids:
                return True
            seen.add(cur)
            cur = parent_map.get(cur)
        return False

    result: list[dict[str, Any]] = []
    for clause in clauses:
        cid = str(clause.get("clause_id") or "")
        if cid.startswith("прил."):
            continue
        if cid in selected_ids or _has_selected_ancestor(cid):
            result.append(clause)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Разбор PDF правил/полиса КАСКО на пункты")
    parser.add_argument("pdf_path", type=pathlib.Path, help="Входной PDF-файл")
    parser.add_argument("out_path", type=pathlib.Path, help="Выходной JSON-файл (UTF-8)")
    parser.add_argument(
        "--select-sections",
        action="store_true",
        help="Оставить только разделы о страховых рисках и исключениях",
    )
    args = parser.parse_args(argv)

    clauses = parse(args.pdf_path)
    if args.select_sections:
        clauses = select_sections(clauses)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(
        json.dumps(clauses, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"OK: {args.pdf_path} -> {args.out_path} (пунктов: {len(clauses)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

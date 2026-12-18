"""Автотесты PDF-парсера (pdf_parser.py)."""
import csv
import json
import pathlib
import subprocess
import sys
from collections import Counter

import pytest

import assemble
import pdf_parser

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYNTHETIC_RULES_PDF = ROOT / "data" / "synthetic" / "rules.pdf"
SYNTHETIC_POLICY_PDF = ROOT / "data" / "synthetic" / "client_policy.pdf"
DEMO_RULES_JSON = ROOT / "demo_data" / "severpolis" / "rules_clauses.json"
DEMO_POLICY_JSON = ROOT / "demo_data" / "severpolis" / "policy_clauses.json"
INGOS_PDF = ROOT / "data" / "raw" / "ingos_2025-05-13.pdf"
INGOS_GOLD = ROOT / "data" / "gold" / "ingos_2025-05-13.csv"
RESO_PDF = ROOT / "data" / "raw" / "reso_2025-02-03.pdf"

EXPECTED_KEYS = {"clause_id", "parent_id", "title", "text", "page", "refs"}


def test_synthetic_rules_pdf_matches_demo_clauses():
    parsed = pdf_parser.parse(SYNTHETIC_RULES_PDF)
    expected = json.loads(DEMO_RULES_JSON.read_text(encoding="utf-8"))

    assert [c["clause_id"] for c in parsed] == [c["clause_id"] for c in expected]
    for got, exp in zip(parsed, expected):
        assert set(got) == EXPECTED_KEYS
        assert got["parent_id"] == exp["parent_id"]
        assert got["page"] == exp["page"]
        assert assemble.normalize_text(got["text"]) == assemble.normalize_text(exp["text"])
        # Колонтитулы и номера страниц вырезаны (в том числе при переносе п. 6.2 на стр. 2)
        assert "СИНТЕТИЧЕСКИЙ ПРИМЕР" not in got["text"]

    by_id = {c["clause_id"]: c for c in parsed}
    assert "6.2" in by_id["4.1"]["refs"]


def test_synthetic_client_policy_pdf_matches_demo_clauses():
    parsed = pdf_parser.parse(SYNTHETIC_POLICY_PDF)
    expected = json.loads(DEMO_POLICY_JSON.read_text(encoding="utf-8"))
    by_id = {c["clause_id"]: c for c in parsed}

    for exp in expected:
        assert exp["clause_id"] in by_id
        got = by_id[exp["clause_id"]]
        assert set(got) == EXPECTED_KEYS
        assert got["page"] == exp["page"]
        assert assemble.normalize_text(got["text"]) == assemble.normalize_text(exp["text"])

    assert "6.1" in by_id["6"]["refs"]
    assert "6.2" in by_id["6"]["refs"]


def test_parsed_synthetic_pdfs_assemble_cleanly():
    rules_clauses = pdf_parser.parse(SYNTHETIC_RULES_PDF)
    policy_clauses = pdf_parser.parse(SYNTHETIC_POLICY_PDF)
    rules_drafts = json.loads((ROOT / "demo_data" / "severpolis" / "rules_drafts.json").read_text(encoding="utf-8"))
    policy_terms = json.loads((ROOT / "demo_data" / "severpolis" / "policy_terms.json").read_text(encoding="utf-8"))

    res = assemble.assemble([
        {"doc_id": "severpolis_rules", "doc_role": "rules", "clauses": rules_clauses, "rule_drafts": rules_drafts},
        {"doc_id": "severpolis_demo", "doc_role": "policy", "clauses": policy_clauses, "rule_drafts": {}},
    ], policy_terms=policy_terms)
    assert res["unresolved"] == []
    assert all(r.quote_verified for r in res["policy"].rules)


def test_select_sections_filters_synthetic_and_preserves_risks_and_exclusions():
    parsed = pdf_parser.parse(SYNTHETIC_RULES_PDF)
    selected = pdf_parser.select_sections(parsed)
    ids = [c["clause_id"] for c in selected]
    assert ids == ["4.1", "4.2", "4.3", "4.4", "4.5", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6"]


def test_article_numbering_and_cross_page_merge():
    """Проверяет нумерацию ст.21 п.1 / ст.21.1 п.1, колонтитулы и перенос пункта на другую страницу."""
    pages = [
        [
            "Правила страхования",
            "1",
            "§ 1. Общие положения",
            "Статья 1. Настоящие правила определяют общий порядок.",
            "§ 6. Страховой случай",
            "Статья 21. Не являются страховыми случаями:",
            "1) хищение комплекта инструментов;",
            "2) потеря ключей от транспортного средства,",
        ],
        [
            "Правила страхования",
            "2",
            "если они оставлены в салоне.",
            "Статья 21.1. Особые нарушения:",
            "1) управление в состоянии опьянения согласно ст. 21.",
        ],
    ]
    headers, footers = pdf_parser._detect_running_headers_footers(pages)
    page_items = [
        (pno, line)
        for pno, raw in enumerate(pages, start=1)
        for line in pdf_parser._clean_page_lines(raw, headers, footers)
    ]
    clauses = pdf_parser._parse_article_mode(page_items)
    by_id = {c["clause_id"]: c for c in clauses}

    assert "ст.21 п.1" in by_id and by_id["ст.21 п.1"]["page"] == 1
    assert "ст.21 п.2" in by_id and by_id["ст.21 п.2"]["page"] == 1
    assert "если они оставлены в салоне." in by_id["ст.21 п.2"]["text"]
    assert "Правила страхования" not in by_id["ст.21 п.2"]["text"]
    assert "ст.21.1 п.1" in by_id and by_id["ст.21.1 п.1"]["page"] == 2
    assert by_id["ст.21.1 п.1"]["parent_id"] == "ст.21.1"
    assert "ст.21" in by_id["ст.21.1 п.1"]["refs"]

    selected_ids = {c["clause_id"] for c in pdf_parser.select_sections(clauses)}
    assert "ст.1" not in selected_ids
    assert {"ст.21 п.1", "ст.21 п.2", "ст.21.1 п.1"} <= selected_ids


def test_cli_writes_utf8_json(tmp_path):
    out_path = tmp_path / "out" / "rules.clauses.json"
    proc = subprocess.run(
        # -X utf8: на Windows дочерний Python пишет в канал в кодировке консоли (cp1251),
        # а тест читает вывод как UTF-8. Режим UTF-8 делает кодировку одинаковой везде.
        [sys.executable, "-X", "utf8", str(ROOT / "pdf_parser.py"), str(SYNTHETIC_RULES_PDF), str(out_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "OK:" in proc.stdout
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data) == 13
    assert data[0]["clause_id"] == "4.1"


def test_ingosstrakh_gold_clauses_and_pages():
    if not INGOS_PDF.exists():
        pytest.skip("data/raw/ingos_2025-05-13.pdf не скачан локально")

    clauses = pdf_parser.parse(INGOS_PDF)
    dups = [cid for cid, cnt in Counter(c["clause_id"] for c in clauses).items() if cnt > 1]
    assert dups == []

    by_id = {c["clause_id"]: c for c in clauses}
    selected_ids = {c["clause_id"] for c in pdf_parser.select_sections(clauses)}
    assert len(selected_ids) < len(clauses) / 2

    with INGOS_GOLD.open(encoding="utf-8-sig", newline="") as fh:
        gold_rows = list(csv.DictReader(fh, delimiter=";"))
    assert len(gold_rows) > 0

    for row in gold_rows:
        cid = row["clause_id"].strip()
        expected_page = int(row["page"])
        assert cid in by_id, f"Не найден пункт {cid}"
        assert by_id[cid]["page"] == expected_page, f"{cid}: ожидалась стр. {expected_page}, получена {by_id[cid]['page']}"
        assert cid in selected_ids, f"{cid} не попал в select_sections"

    assert "ст.21.1 п.1" in by_id
    assert by_id["ст.21.1 п.1"]["parent_id"] == "ст.21.1"


def test_reso_key_clauses_and_select_sections():
    if not RESO_PDF.exists():
        pytest.skip("data/raw/reso_2025-02-03.pdf не скачан локально")

    clauses = pdf_parser.parse(RESO_PDF)
    dups = [cid for cid, cnt in Counter(c["clause_id"] for c in clauses).items() if cnt > 1]
    assert dups == []

    by_id = {c["clause_id"]: c for c in clauses}
    selected_ids = {c["clause_id"] for c in pdf_parser.select_sections(clauses)}
    assert len(selected_ids) < len(clauses) / 2

    for cid in ("4.1.1", "4.1.1.1", "4.1.2", "4.1.2.1", "4.2.6", "4.2.8", "4.2.15"):
        assert cid in by_id, f"РЕСО: не найден {cid}"
        assert cid in selected_ids, f"РЕСО: {cid} не попал в select_sections"


def test_dot_mode_handles_cover_toc_early_annex_paragraph_and_twopart_heading():
    """Титульное оглавление без отточия, Приложение до основного текста, §-разделы и заголовки с точкой."""
    page_items = [
        # Титульное оглавление без отточия и упоминание приложения на стр. 1
        (1, "1. Общие положения"),
        (1, "2. Страховые риски"),
        (1, "Приложение № 9"),
        # Реальный текст правил с стр. 2
        (2, "1. ОБЩИЕ ПОЛОЖЕНИЯ"),
        (2, "1.1. Настоящие правила регулируют страхование."),
        (3, "§2. СТРАХОВОЙ СЛУЧАЙ, СТРАХОВОЙ РИСК"),
        (3, "2.1. Покрывается ДТП."),
        (4, "3. СТРАХОВЫЕ СЛУЧАИ. СТРАХОВЫЕ РИСКИ"),
        (4, "3.1. Покрывается угон автомобиля."),
        (4, "3.1. Продолжение ошибочно продублированного номера."),
    ]
    clauses = pdf_parser._parse_dot_mode(page_items)
    ids = [c["clause_id"] for c in clauses]
    assert ids == ["1.1", "2.1", "3.1"]
    assert all(not cid.startswith("прил.") for cid in ids)

    by_id = {c["clause_id"]: c for c in clauses}
    assert by_id["2.1"]["title"] == "СТРАХОВОЙ СЛУЧАЙ, СТРАХОВОЙ РИСК"
    assert by_id["3.1"]["title"] == "СТРАХОВЫЕ СЛУЧАИ. СТРАХОВЫЕ РИСКИ"

    selected_ids = [c["clause_id"] for c in pdf_parser.select_sections(clauses)]
    assert selected_ids == ["2.1", "3.1"]


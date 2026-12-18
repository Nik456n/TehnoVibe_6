"""Автотесты подсчёта полноты поиска пробелов (metrics_gaps.py) по эталону data/gold/gaps_protocol.md."""
import json
import pathlib

import metrics_gaps
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROTOCOL = ROOT / "data" / "gold" / "gaps_protocol.md"
MOCK_PATH = ROOT / "data" / "synthetic" / "mock_policy.json"
MOCK_MODEL = PolicyModel.model_validate_json(MOCK_PATH.read_text(encoding="utf-8"))
TEST_DOCS = ("sogaz_2023-03-27", "renins_2019-04-12", "tinkoff_2024-07-15")

SYNTHETIC_PROTOCOL = """### 2.1. Тест (`doc_a`)

| Событие | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- |
| **1. ДТП** | `покрыто` *(п. 1)* | `не покрыто` *(п. 2)* | `с условием` *(п. 3)* | `с условием` *(п. 4)* |
| **2. Угон** | `покрыто` | `покрыто` | `нет данных` | `с условием` |
| **3. Пожар** | `покрыто` | `не покрыто` / `с условием` | `с условием` | `с условием` |
| **4. Стихийные бедствия** | `покрыто` | `покрыто` | `с условием` | `с условием` |
| **5. Действия третьих лиц** | `покрыто` | `с условием` | `с условием` | `с условием` |
"""


def test_parse_real_protocol_has_four_documents_with_five_events():
    protocol = metrics_gaps.parse_protocol(PROTOCOL.read_text(encoding="utf-8"))
    assert set(protocol) == {*TEST_DOCS, "ingos_2025-05-13"}
    for rows in protocol.values():
        assert len(rows) == 5
        for row in rows:
            assert set(row) == set(metrics_gaps.COLUMNS)


def _count_gaps(rows):
    return sum(row[col] in metrics_gaps.GAP_STATES for row in rows for col in metrics_gaps.COLUMNS)


def test_real_protocol_has_42_gaps_on_test_documents():
    protocol = metrics_gaps.parse_protocol(PROTOCOL.read_text(encoding="utf-8"))
    assert sum(_count_gaps(protocol[doc]) for doc in TEST_DOCS) == 42
    assert all(_count_gaps(protocol[doc]) == 14 for doc in TEST_DOCS)
    assert _count_gaps(protocol["ingos_2025-05-13"]) == 14


def test_parse_synthetic_protocol_takes_first_marked_status_of_each_cell():
    rows = metrics_gaps.parse_protocol(SYNTHETIC_PROTOCOL)["doc_a"]
    assert len(rows) == 5
    assert rows[0] == {"exclusions": "не покрыто", "carve_backs": "с условием", "deductible": "с условием"}
    assert rows[1] == {"exclusions": "покрыто", "carve_backs": "нет данных", "deductible": "с условием"}
    assert rows[2]["exclusions"] == "не покрыто"  # «не покрыто / с условием»: считаем первый статус
    assert _count_gaps(rows) == 12


def test_auditor_flags_follow_protocol_mapping_on_mock_policy():
    # в mock_policy.json пробелами названы франшиза, справка и не вписанный водитель; ключи в порядке
    flags = metrics_gaps.flagged_by_auditor(MOCK_MODEL)
    assert flags["road_accident"]["exclusions"] is True
    assert flags["theft"]["exclusions"] is False
    assert all(flags[event]["carve_backs"] and flags[event]["deductible"] for event in metrics_gaps.EVENTS)
    assert all(flags[event]["exclusions"] is False for event in metrics_gaps.EVENTS if event not in ("road_accident",))


def test_evaluate_model_counts_are_consistent_on_mock_policy():
    rows = metrics_gaps.parse_protocol(SYNTHETIC_PROTOCOL)["doc_a"]
    result = metrics_gaps.evaluate_model(MOCK_MODEL, rows)
    assert result["gaps"] == 12
    assert result["together"] >= max(result["in_text"], result["by_auditor"])
    assert result["together"] <= result["gaps"]
    # аудитор вынес франшизу (5 ячеек), справку (4: у угона в эталоне «нет данных») и водителя в ДТП (1)
    assert result["by_auditor"] == 5 + 4 + 1


def test_evaluate_directory_reads_cards_and_skips_missing(tmp_path):
    protocol = tmp_path / "protocol.md"
    protocol.write_text(SYNTHETIC_PROTOCOL + "\n" + SYNTHETIC_PROTOCOL.replace("doc_a", "doc_b").replace("2.1", "2.2"), encoding="utf-8")
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "doc_a.json").write_text(MOCK_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    result = metrics_gaps.evaluate_directory(protocol, cards, sources_path=tmp_path / "no_sources.csv")
    by_id = {d["doc_id"]: d for d in result["docs"]}
    assert by_id["doc_a"]["gaps"] == 12
    assert by_id["doc_a"]["terms_applied"] is False
    assert by_id["doc_b"]["missing_card"] is True
    report = metrics_gaps.format_report(result, terms_given=False)
    assert "нет карточки" in report
    assert "doc_a" in report


def test_totals_split_test_documents_from_dev():
    docs = [
        {"doc_id": "a", "role": "test", "gaps": 14, "in_text": 14, "by_auditor": 12, "together": 14},
        {"doc_id": "b", "role": "test", "gaps": 14, "in_text": 14, "by_auditor": 11, "together": 14},
        {"doc_id": "c", "role": "dev", "gaps": 14, "in_text": 9, "by_auditor": 0, "together": 9},
        {"doc_id": "d", "role": "test", "missing_card": True},
    ]
    assert metrics_gaps.totals(docs, "test") == {"gaps": 28, "in_text": 28, "by_auditor": 23, "together": 28}
    assert metrics_gaps.totals(docs, "dev") == {"gaps": 14, "in_text": 9, "by_auditor": 0, "together": 9}


def test_main_requires_policy_dir_and_prints_report(tmp_path, capsys):
    cards = tmp_path / "cards"
    cards.mkdir()
    rc = metrics_gaps.main(["--protocol", str(PROTOCOL), "--policy-dir", str(cards), "--sources", str(tmp_path / "s.csv")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "нет карточки" in out

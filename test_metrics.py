"""Автотесты подсчёта метрик (metrics.py) на сценариях и разметке исключений data/gold."""
import pathlib
import subprocess
import sys

import metrics
import pipeline
from schema import PolicyModel

HERE = pathlib.Path(__file__).parent
MOCK_MODEL = PolicyModel.model_validate_json((HERE / "mock_policy.json").read_text(encoding="utf-8"))
DEMO_DIR = HERE / "demo_data" / "severpolis"


def test_evaluate_scenarios_accuracy_and_mismatches(tmp_path):
    policy = pipeline.analyze(DEMO_DIR)["policy"]
    csv_path = tmp_path / "scenarios.csv"
    csv_path.write_text(
        "\n".join([
            "case_id;doc_id;event;facts;expected_verdict;clause_id;comment",
            "SC-1;severpolis_demo;road_accident;driver_listed=да, driver_intoxicated=нет, driver_has_license=да, authority_certificate=да;covered;4.1;ok",
            "SC-2;severpolis_demo;road_accident;driver_listed=да, driver_intoxicated=да;не покрывается;5.2;ok_ru",
            "SC-3;severpolis_demo;road_accident;driver_listed=да, driver_intoxicated=нет, driver_has_license=да;covered;9.9;wrong_clause",
            "SC-4;severpolis_demo;theft;keys_or_docs_left_in_car=да, keys_taken_by_robbery=нет;covered;5.6;wrong_verdict",
        ]),
        encoding="utf-8-sig",
    )

    res = metrics.evaluate_scenarios(policy, csv_path)
    assert res["total"] == 4
    assert res["matched"] == 2
    assert res["accuracy"] == 0.5
    reasons = {m["case_id"]: m["reason"] for m in res["mismatches"]}
    assert reasons["SC-3"] == "clause_mismatch"
    assert reasons["SC-4"] == "verdict_mismatch"


def test_evaluate_exclusions_supports_ru_and_en_kind_and_reports_diff(tmp_path):
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    # Шаблон и scenarios.csv в папке gold должны игнорироваться
    (gold_dir / "exclusions_template.csv").write_text(
        "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment\n"
        "mock_rules;9.9;1;exclusion;;;;ignored;;\n",
        encoding="utf-8",
    )
    (gold_dir / "scenarios.csv").write_text("case_id;event\n", encoding="utf-8")

    # В mock_policy.json исключения в пунктах: 4.2.3, 4.2.4, 4.3.1, 4.4.2, 4.5.1
    # В разметке укажем 4 совпадающих (часть как «запрет», часть как «exclusion»),
    # 1 лишнее в разметке (4.9.9 -> FN), и отсутствует 4.5.1 (значит в модели это FP), плюс одну оговорку (не учитывать).
    (gold_dir / "mock_rules.csv").write_text(
        "\n".join([
            "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment",
            "mock_rules;4.2.3;7;запрет;road_accident;driver_listed;false;q1;a;",
            "mock_rules;4.2.4;7;EXCLUSION;road_accident;driver_intoxicated;true;q2;a;",
            "mock_rules;4.3.1;8;запрет;theft;keys_or_docs_left_in_car;true;q3;a;",
            "mock_rules;4.3.1.1;8;оговорка;theft;keys_taken_by_robbery;true;cb;a;",
            "mock_rules;4.4.2;9;запрет;natural;;;q4;a;",
            "mock_rules;4.9.9;10;exclusion;fire;;;missing;a;",
        ]),
        encoding="utf-8-sig",
    )

    res = metrics.evaluate_exclusions(MOCK_MODEL, gold_dir)
    assert res["tp"] == 4
    assert res["predicted_count"] == 5
    assert res["gold_count"] == 5
    assert res["precision"] == 4 / 5
    assert res["recall"] == 4 / 5
    assert res["false_positives"] == ["4.5.1"]
    assert res["false_negatives"] == ["4.9.9"]


def test_metrics_cli_prints_both_metrics_and_mismatches(tmp_path):
    sc_path = tmp_path / "scenarios.csv"
    sc_path.write_text(
        "case_id;doc_id;event;facts;expected_verdict;clause_id;comment\n"
        "SC-1;severpolis_demo;road_accident;driver_listed=да, driver_intoxicated=нет, driver_has_license=да, authority_certificate=да;covered;4.1;ok\n",
        encoding="utf-8-sig",
    )
    gold_path = tmp_path / "gold.csv"
    gold_path.write_text(
        "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment\n"
        "severpolis_rules;5.1;1;запрет;;;;q;a;\n"
        "severpolis_rules;5.9;1;exclusion;;;;q;a;\n",
        encoding="utf-8-sig",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(HERE / "metrics.py"),
            "--demo",
            str(DEMO_DIR),
            "--scenarios",
            str(sc_path),
            "--gold",
            str(gold_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out = proc.stdout
    assert "Сценарии: 1/1" in out
    assert "Исключения: precision=" in out
    assert "Расхождения:" in out
    assert "п. 5.9" in out

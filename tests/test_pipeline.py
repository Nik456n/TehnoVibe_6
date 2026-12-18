"""Тесты склейки (pipeline.py) на demo_data/severpolis и сценариях synthetic_policy."""
import csv
import pathlib

import pytest

import engine
import pipeline
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo_data" / "severpolis"

# 18 сценариев из data/synthetic/scenarios.csv (ветка synthetic_policy)
SYNTHETIC_SCENARIOS = [
    ("SC-01", "road_accident", {"driver_listed": True, "driver_intoxicated": False, "driver_has_license": True, "authority_certificate": True}, "covered", "4.1"),
    ("SC-02", "road_accident", {"driver_listed": True, "driver_intoxicated": True, "driver_has_license": True}, "not_covered", "5.2"),
    ("SC-03", "road_accident", {"driver_listed": True, "driver_has_license": True}, "depends", "5.2"),
    ("SC-04", "theft", {"authority_certificate": True, "keys_or_docs_left_in_car": False, "keys_taken_by_robbery": False}, "covered", "4.2"),
    ("SC-05", "theft", {"keys_or_docs_left_in_car": True, "keys_taken_by_robbery": False, "authority_certificate": True}, "not_covered", "5.6"),
    ("SC-06", "theft", {"keys_or_docs_left_in_car": False}, "depends", "4.2"),
    ("SC-07", "fire", {"driver_intoxicated": False, "intentional_damage": False, "authority_certificate": True}, "covered", "4.3"),
    ("SC-08", "fire", {"intentional_damage": True, "authority_certificate": True}, "not_covered", "5.1"),
    ("SC-09", "fire", {"intentional_damage": False}, "depends", "4.3"),
    ("SC-10", "natural", {"authority_certificate": True, "intentional_damage": False}, "covered", "4.4"),
    ("SC-11", "natural", {"intentional_damage": True, "authority_certificate": True}, "not_covered", "5.1"),
    ("SC-12", "natural", {}, "depends", "4.4"),
    ("SC-13", "third_party", {"authority_certificate": True, "intentional_damage": False}, "covered", "4.5"),
    ("SC-14", "third_party", {"authority_certificate": True, "intentional_damage": True}, "not_covered", "5.1"),
    ("SC-15", "third_party", {}, "depends", "4.5"),
    ("SC-16", "road_accident", {"driver_listed": False, "driver_intoxicated": False, "driver_has_license": True}, "not_covered", "5.3"),
    ("SC-17", "theft", {"keys_or_docs_left_in_car": True, "keys_taken_by_robbery": True, "authority_certificate": True}, "covered", "5.6"),
    ("SC-18", "road_accident", {"driver_listed": True, "driver_intoxicated": False, "driver_has_license": False}, "not_covered", "5.5"),
]


def test_analyze_severpolis_returns_expected_contract():
    res = pipeline.analyze(DEMO_DIR)
    assert set(res) == {"policy", "explanation", "gaps", "unresolved", "other_notes"}
    assert res["unresolved"] == []

    policy = PolicyModel.model_validate_json(res["policy"].model_dump_json())
    assert policy.insurer == "АО «СеверПолис»"
    assert policy.sum_insured_rub == 2_500_000
    assert len(policy.selected_events) == 5
    assert len(policy.deductibles) == 1
    assert len(policy.rules) == 11
    assert all(r.quote_verified for r in policy.rules)


@pytest.mark.parametrize("case_id,event,facts,expected_verdict,expected_clause", SYNTHETIC_SCENARIOS,
                         ids=[s[0] for s in SYNTHETIC_SCENARIOS])
def test_synthetic_scenarios_match(case_id, event, facts, expected_verdict, expected_clause):
    policy = pipeline.analyze(DEMO_DIR)["policy"]
    got = engine.evaluate(policy, event, facts, 100_000)
    assert got["verdict"] == expected_verdict, case_id
    assert expected_clause in {c["clause_id"] for c in got["citations"]}, case_id


def test_synthetic_scenarios_csv_if_present():
    csv_path = ROOT / "data" / "synthetic" / "scenarios.csv"
    if not csv_path.exists():
        pytest.skip("data/synthetic/scenarios.csv отсутствует в текущей ветке")

    policy = pipeline.analyze(DEMO_DIR)["policy"]
    with csv_path.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    assert len(rows) == 18
    for row in rows:
        facts = {}
        for part in (row["facts"] or "").split(","):
            part = part.strip()
            if not part:
                continue
            k, v = part.split("=")
            facts[k.strip()] = v.strip().lower() == "да"
        got = engine.evaluate(policy, row["event"], facts)
        assert got["verdict"] == row["expected_verdict"], row["case_id"]
        assert row["clause_id"] in {c["clause_id"] for c in got["citations"]}, row["case_id"]


def test_missing_folder_raises():
    with pytest.raises(FileNotFoundError):
        pipeline.analyze(ROOT / "demo_data" / "does_not_exist")

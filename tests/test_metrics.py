"""Автотесты подсчёта метрик (metrics.py) на сценариях и разметке исключений data/gold."""
import json
import pathlib
import subprocess
import sys

import metrics
import pipeline
from schema import PolicyModel

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOCK_MODEL = PolicyModel.model_validate_json((ROOT / "data" / "synthetic" / "mock_policy.json").read_text(encoding="utf-8"))
DEMO_DIR = ROOT / "demo_data" / "severpolis"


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


QUOTES = {r.source.clause_id: r.source.quote for r in MOCK_MODEL.rules}


def _gold_csv(path, rows, doc_id="mock_rules"):
    header = "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment"
    lines = [header]
    for clause_id, kind, quote in rows:
        lines.append(f'{doc_id};{clause_id};7;{kind};;;;"{quote}";a;')
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def _model_with_clause_id(clause_id_from: str, clause_id_to: str) -> PolicyModel:
    data = json.loads(MOCK_MODEL.model_dump_json())
    for rule in data["rules"]:
        if rule["source"]["clause_id"] == clause_id_from:
            rule["source"]["clause_id"] = clause_id_to
    return PolicyModel.model_validate(data)


def test_evaluate_exclusions_matches_by_quote_and_reports_diff(tmp_path):
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    # Шаблон и scenarios.csv в папке gold должны игнорироваться
    (gold_dir / "exclusions_template.csv").write_text(
        "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment\n"
        "mock_rules;9.9;1;exclusion;;;;ignored;;\n",
        encoding="utf-8",
    )
    (gold_dir / "scenarios.csv").write_text("case_id;event\n", encoding="utf-8")

    # Номера в разметке нарочно в другом стиле: сверка идёт по цитатам. Регистр и кавычки тоже другие.
    _gold_csv(gold_dir / "mock_rules.csv", [
        ('п. 4.2.3 пп. "а"', "запрет", QUOTES["4.2.3"]),
        ("4.2.4", "EXCLUSION", "«" + QUOTES["4.2.4"].upper() + "»"),
        ("4.3.1", "запрет", QUOTES["4.3.1"]),
        ("4.3.1.1", "оговорка", QUOTES["4.3.1.1"]),
        ("4.4.2", "запрет", QUOTES["4.4.2"]),
        ("4.9.9", "exclusion", "Совсем другой пункт про то, чего в модели нет и быть не должно."),
    ])

    res = metrics.evaluate_exclusions(MOCK_MODEL, gold_dir)
    assert res["no_common_docs"] is False
    assert res["tp_predicted"] == 4 and res["predicted_count"] == 5
    assert res["tp_gold"] == 4 and res["gold_count"] == 5
    assert res["precision"] == 4 / 5
    assert res["recall"] == 4 / 5
    assert res["false_positives"] == ["4.5.1"]
    assert res["false_negatives"] == ["4.9.9"]


def test_quotes_match_ignores_case_yo_quotes_and_hyphen_breaks():
    base = "Не покрывается ущерб, если водитель находился в состоянии опьянения."
    assert metrics.quotes_match(base, base.upper())
    assert metrics.quotes_match("Всё, что связано с ремонтом", "все что связано с ремонтом")
    assert metrics.quotes_match("согласно «нормативно- правовым» актам", 'согласно "нормативно-правовым" актам')
    # размеченный фрагмент целиком внутри более длинной цитаты, и наоборот
    assert metrics.quotes_match("водитель находился в состоянии опьянения", base)
    assert metrics.quotes_match(base, "водитель находился в состоянии опьянения")
    # одно лишнее слово в 10 словах: не меньше 80% слов совпало по порядку
    assert metrics.quotes_match(
        "хищение ТС если ключи были оставлены в салоне без присмотра владельца",
        "хищение ТС если ключи были явно оставлены в салоне без присмотра владельца",
    )
    assert not metrics.quotes_match(base, "Страховая сумма устанавливается по соглашению сторон договора.")
    # короткие общие фразы не считаются совпадением, если не входят целиком
    assert not metrics.quotes_match("не покрывается ущерб", "ущерб не покрывается")


def test_exclusions_from_unmarked_sections_are_not_counted(tmp_path):
    gold_path = tmp_path / "mock_rules.csv"
    _gold_csv(gold_path, [(cid, "запрет", QUOTES[cid]) for cid in ("4.2.3", "4.2.4", "4.3.1", "4.4.2")])
    model = _model_with_clause_id("4.5.1", "7.1")  # раздел 7 в разметке не размечен

    res = metrics.evaluate_exclusions(model, gold_path)
    assert res["out_of_scope"] == 1
    assert res["predicted_count"] == 4
    assert res["precision"] == 1.0 and res["recall"] == 1.0


def test_prediction_matching_gold_carve_back_is_false_positive_with_note(tmp_path):
    gold_path = tmp_path / "mock_rules.csv"
    _gold_csv(gold_path, [
        ("4.5.1", "оговорка", QUOTES["4.5.1"]),
        ("4.2.3", "запрет", QUOTES["4.2.3"]),
    ])
    res = metrics.evaluate_exclusions(MOCK_MODEL, gold_path)
    fp = [m for m in res["mismatches"] if m["type"] == "false_positive" and m["clause_id"] == "4.5.1"]
    assert fp and "другой вид" in fp[0]["note"]


def test_no_common_docs_is_reported_instead_of_zero_precision(tmp_path):
    gold_path = tmp_path / "other.csv"
    gold_path.write_text(
        "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment\n"
        "other_doc;1.1;1;запрет;;;;Какая-то совсем другая цитата документа;a;\n",
        encoding="utf-8-sig",
    )
    res = metrics.evaluate_exclusions(MOCK_MODEL, gold_path)
    assert res["no_common_docs"] is True
    report = metrics.format_report({
        "scenarios": {"matched": 0, "total": 0, "accuracy": 0.0, "mismatches": []},
        "exclusions": res,
    })
    assert "нет общих документов" in report
    assert "precision=0" not in report


def test_clause_matches_accepts_sub_items_but_not_prefix_collisions():
    assert metrics._clause_matches("4.4.1", "4.4.1 п.2")
    assert metrics._clause_matches("п. 4.4.1", "4.4.1")
    assert metrics._clause_matches("ст.21", "ст.21 п.1")
    assert not metrics._clause_matches("4.4.1", "4.4.10")
    assert not metrics._clause_matches("", "4.4.1")


def test_scenarios_filter_by_doc_id_and_invalid_row_does_not_crash(tmp_path):
    csv_path = tmp_path / "scenarios.csv"
    csv_path.write_text(
        "\n".join([
            "case_id;doc_id;event;facts;expected_verdict;clause_id;comment",
            "A-1;mock_rules;road_accident;driver_listed=да, driver_intoxicated=да, driver_has_license=да;not_covered;4.2.4;ok",
            "A-2;mock_rules;road_accident;theft_qualification=кража;covered;3.1;неизвестный факт",
            "B-1;other_doc;road_accident;driver_listed=да;covered;3.1;чужой документ",
        ]),
        encoding="utf-8-sig",
    )
    res = metrics.evaluate_scenarios(MOCK_MODEL, csv_path, doc_id="mock_rules")
    assert res["total"] == 2 and res["matched"] == 1
    assert [m["reason"] for m in res["mismatches"]] == ["invalid_row"]


def test_directory_mode_reports_per_document_and_role_totals(tmp_path, capsys):
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "mock_rules.json").write_text(MOCK_MODEL.model_dump_json(), encoding="utf-8")
    gold = tmp_path / "gold"
    gold.mkdir()
    _gold_csv(gold / "mock_rules.csv", [(cid, "запрет", QUOTES[cid]) for cid in ("4.2.3", "4.2.4")])
    (gold / "no_card.csv").write_text(
        "doc_id;clause_id;page;kind;events;fact;equals;quote;annotator;comment\n"
        "no_card_doc;1.1;1;запрет;;;;Цитата документа без готовой карточки;a;\n",
        encoding="utf-8-sig",
    )
    sources = tmp_path / "sources.csv"
    sources.write_text(
        "doc_id;insurer;url;edition;downloaded_at;role\n"
        "mock_rules;Учебный;u;2026-01-01;2026-12-17;test\n"
        "no_card_doc;Другой;u;2026-01-01;2026-12-17;dev\n",
        encoding="utf-8-sig",
    )
    scenarios = tmp_path / "scenarios.csv"
    scenarios.write_text(
        "case_id;doc_id;event;facts;expected_verdict;clause_id;comment\n"
        "A-1;mock_rules;road_accident;driver_listed=да, driver_intoxicated=да, driver_has_license=да;not_covered;4.2.4;ok\n"
        "A-2;mock_rules;road_accident;driver_listed=да, driver_intoxicated=нет, driver_has_license=да;covered;3.1;ok\n",
        encoding="utf-8-sig",
    )

    code = metrics.main([
        "--policy-dir", str(cards), "--gold", str(gold),
        "--scenarios", str(scenarios), "--sources", str(sources),
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "mock_rules" in out and "НЕТ КАРТОЧКИ" in out
    assert "ТЕСТОВЫЕ документы" in out
    assert "сценарии 2/2" in out
    # у документа без карточки нет цифр, и в итоги разработки он не попадает
    assert "Документы разработки" not in out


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
            str(ROOT / "metrics.py"),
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


def _rules_only_card() -> PolicyModel:
    """Карточка в том виде, в каком её делает extract.py: правила есть, параметров полиса нет."""
    return MOCK_MODEL.model_copy(update={
        "selected_events": None, "selected_events_source": None,
        "sum_insured_rub": None, "deductibles": [], "payout_blocked": True,
    })


def _terms_folder(root: pathlib.Path, doc_id: str) -> None:
    folder = root / doc_id
    folder.mkdir(parents=True)
    for name in ("policy_clauses.json", "policy_terms.json", "meta.json"):
        (folder / name).write_bytes((ROOT / "demo_data" / "tinkoff_2024-07-15" / name).read_bytes())


def test_client_terms_turn_no_data_into_real_scenario_verdicts(tmp_path):
    card = _rules_only_card()
    _terms_folder(tmp_path / "demo", "mock_rules")
    scenarios = tmp_path / "scenarios.csv"
    scenarios.write_text(
        "case_id;doc_id;event;facts;expected_verdict;clause_id;comment\n"
        "A-1;mock_rules;road_accident;driver_listed=да, driver_intoxicated=да, driver_has_license=да;not_covered;4.2.4;ok\n"
        "A-2;mock_rules;road_accident;driver_listed=да, driver_intoxicated=нет, driver_has_license=да;covered;3.1;ok\n",
        encoding="utf-8-sig",
    )

    # без параметров полиса движок честно говорит «нет данных»: сценарии не совпадают
    assert metrics.evaluate_scenarios(card, scenarios, doc_id="mock_rules")["matched"] == 0

    with_terms = metrics.apply_client_terms(card, tmp_path / "demo" / "mock_rules")
    assert with_terms is not None
    assert len(with_terms.selected_events) == 5 and with_terms.sum_insured_rub == 2_500_000
    assert [d.amount_rub for d in with_terms.deductibles] == [30_000] and not with_terms.payout_blocked
    assert len(with_terms.rules) == len(card.rules)  # правила остались теми, что извлекла нейросеть
    assert metrics.evaluate_scenarios(with_terms, scenarios, doc_id="mock_rules")["matched"] == 2


def test_apply_client_terms_without_folder_returns_none(tmp_path):
    assert metrics.apply_client_terms(_rules_only_card(), tmp_path / "нет_такой_папки") is None


def test_directory_mode_with_terms_dir_counts_scenarios_and_warns_when_terms_missing(tmp_path, capsys):
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "mock_rules.json").write_text(_rules_only_card().model_dump_json(), encoding="utf-8")
    (cards / "other_doc.json").write_text(_rules_only_card().model_dump_json(), encoding="utf-8")
    gold = tmp_path / "gold"
    gold.mkdir()
    for doc in ("mock_rules", "other_doc"):
        _gold_csv(gold / f"{doc}.csv", [(cid, "запрет", QUOTES[cid]) for cid in ("4.2.3", "4.2.4")], doc_id=doc)
    sources = tmp_path / "sources.csv"
    sources.write_text(
        "doc_id;insurer;url;edition;downloaded_at;role\n"
        "mock_rules;Учебный;u;2026-01-01;2026-12-17;test\n"
        "other_doc;Другой;u;2026-01-01;2026-12-17;test\n",
        encoding="utf-8-sig",
    )
    scenarios = tmp_path / "scenarios.csv"
    scenarios.write_text(
        "case_id;doc_id;event;facts;expected_verdict;clause_id;comment\n"
        "A-1;mock_rules;road_accident;driver_listed=да, driver_intoxicated=да, driver_has_license=да;not_covered;4.2.4;ok\n"
        "B-1;other_doc;road_accident;driver_listed=да, driver_intoxicated=да, driver_has_license=да;not_covered;4.2.4;ok\n",
        encoding="utf-8-sig",
    )
    _terms_folder(tmp_path / "demo", "mock_rules")  # для other_doc параметров нет

    code = metrics.main([
        "--policy-dir", str(cards), "--gold", str(gold), "--scenarios", str(scenarios),
        "--sources", str(sources), "--terms-dir", str(tmp_path / "demo"),
    ])
    out = capsys.readouterr().out
    assert code == 0
    rows = {line.split()[0]: line.split()[-1] for line in out.splitlines() if line.startswith(("mock_rules ", "other_doc "))}
    assert rows == {"mock_rules": "1/1", "other_doc": "0/1"}  # у other_doc параметров нет: «нет данных»
    assert "сценарии 1/2 (50%)" in out
    assert "Нет параметров учебного полиса" in out and out.rstrip().endswith("other_doc")

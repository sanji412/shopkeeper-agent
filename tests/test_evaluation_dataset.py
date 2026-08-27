import json
from collections import Counter
from pathlib import Path

import pytest

from app.evaluation.dataset import DatasetValidationError, load_cases


def _case(case_id: str, difficulty: str) -> dict:
    return {
        "id": case_id,
        "difficulty": difficulty,
        "category": "aggregation",
        "question": f"问题 {case_id}",
        "gold_sql": "SELECT COUNT(*) AS 订单总数 FROM fact_order",
        "order_sensitive": False,
    }


def _balanced_records() -> list[dict]:
    return [
        _case(f"{difficulty}-{index:02d}", difficulty)
        for difficulty in ("easy", "medium", "hard")
        for index in range(1, 11)
    ]


def _write_records(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def test_real_dataset_contains_balanced_30_cases():
    cases = load_cases(Path("evals/cases.json"))

    assert len(cases) == 30
    assert Counter(case.difficulty for case in cases) == {
        "easy": 10,
        "medium": 10,
        "hard": 10,
    }
    assert len({case.id for case in cases}) == 30


def test_real_dataset_only_requires_order_when_question_requests_ranking():
    cases = load_cases(Path("evals/cases.json"))

    assert {case.id for case in cases if case.order_sensitive} == {
        "medium-01",
        "medium-02",
        "medium-03",
        "medium-06",
        "medium-07",
        "hard-03",
        "hard-07",
        "hard-10",
    }


def test_ranked_cases_state_the_gold_sql_tie_break_rule():
    cases = load_cases(Path("evals/cases.json"))
    cases_with_secondary_order = [
        case
        for case in cases
        if case.order_sensitive and " DESC," in case.gold_sql.upper()
    ]

    assert cases_with_secondary_order
    assert all("相同时" in case.question for case in cases_with_secondary_order)


def test_dataset_rejects_duplicate_ids(tmp_path):
    records = _balanced_records()
    records[1]["id"] = records[0]["id"]
    path = tmp_path / "cases.json"
    _write_records(path, records)

    with pytest.raises(DatasetValidationError, match="重复"):
        load_cases(path)


def test_dataset_rejects_non_read_only_gold_sql(tmp_path):
    records = _balanced_records()
    records[0]["gold_sql"] = "DELETE FROM fact_order"
    path = tmp_path / "cases.json"
    _write_records(path, records)

    with pytest.raises(DatasetValidationError, match="easy-01"):
        load_cases(path)


def test_dataset_rejects_wrong_case_count(tmp_path):
    records = _balanced_records()[:-1]
    path = tmp_path / "cases.json"
    _write_records(path, records)

    with pytest.raises(DatasetValidationError, match="30"):
        load_cases(path)


def test_dataset_rejects_wrong_field_type(tmp_path):
    records = _balanced_records()
    records[0]["order_sensitive"] = "false"
    path = tmp_path / "cases.json"
    _write_records(path, records)

    with pytest.raises(DatasetValidationError, match="order_sensitive"):
        load_cases(path)

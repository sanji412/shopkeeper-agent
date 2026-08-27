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


def test_group_winner_case_keeps_all_sales_ties_without_hidden_brand_order():
    cases = {case.id: case for case in load_cases(Path("evals/cases.json"))}
    sql = cases["hard-08"].gold_sql.upper()

    assert "RANK()" in sql
    assert "ROW_NUMBER()" not in sql
    assert "品牌 ASC" not in cases["hard-08"].gold_sql


def test_top_n_cases_keep_boundary_ties_without_hidden_name_order():
    cases = {case.id: case for case in load_cases(Path("evals/cases.json"))}

    for case_id in ("medium-03", "medium-06", "hard-03", "hard-07"):
        sql = cases[case_id].gold_sql.upper()
        assert "RANK()" in sql
        assert "WHERE RANKING <=" in sql
        assert " ASC" not in sql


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

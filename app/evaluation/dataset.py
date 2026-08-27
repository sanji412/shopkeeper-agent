"""Load and validate the fixed Text-to-SQL benchmark dataset."""

import json
import re
from collections import Counter
from pathlib import Path

from app.evaluation.models import EvaluationCase
from app.security.sql_guard import SQLGuard, UnsafeSQLError

ALLOWED_DIFFICULTIES = ("easy", "medium", "hard")
ALLOWED_DW_TABLES = {
    "fact_order",
    "dim_region",
    "dim_customer",
    "dim_product",
    "dim_date",
}
REQUIRED_FIELDS = {
    "id",
    "difficulty",
    "category",
    "question",
    "gold_sql",
    "order_sensitive",
}
CASE_ID_PATTERN = re.compile(r"^(easy|medium|hard)-\d{2}$")


class DatasetValidationError(ValueError):
    """Raised when benchmark data is malformed or unsafe."""


def load_cases(path: Path) -> list[EvaluationCase]:
    """Load exactly 30 balanced, safe evaluation cases from JSON."""

    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"无法读取评测集 {path}：{exc}") from exc

    if not isinstance(records, list):
        raise DatasetValidationError("评测集顶层必须是 JSON 数组")
    if len(records) != 30:
        raise DatasetValidationError(
            f"评测集必须恰好包含 30 条，实际为 {len(records)} 条"
        )

    guard = SQLGuard(max_rows=200)
    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()

    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise DatasetValidationError(f"第 {index} 条用例必须是 JSON 对象")

        case_id = record.get("id", f"第 {index} 条")
        actual_fields = set(record)
        if actual_fields != REQUIRED_FIELDS:
            missing = sorted(REQUIRED_FIELDS - actual_fields)
            extra = sorted(actual_fields - REQUIRED_FIELDS)
            raise DatasetValidationError(
                f"{case_id} 字段不完整：missing={missing}, extra={extra}"
            )

        _validate_field_types(case_id, record)
        difficulty = record["difficulty"]

        if not CASE_ID_PATTERN.fullmatch(record["id"]):
            raise DatasetValidationError(f"{case_id} 的 id 格式不正确")
        if not record["id"].startswith(f"{difficulty}-"):
            raise DatasetValidationError(f"{case_id} 的 id 与 difficulty 不一致")
        if record["id"] in seen_ids:
            raise DatasetValidationError(f"存在重复 id：{record['id']}")
        seen_ids.add(record["id"])

        for field_name in ("category", "question", "gold_sql"):
            if not record[field_name].strip():
                raise DatasetValidationError(f"{case_id} 的 {field_name} 不能为空")

        try:
            safe_gold_sql = guard.prepare(
                record["gold_sql"], allowed_tables=ALLOWED_DW_TABLES
            )
        except UnsafeSQLError as exc:
            raise DatasetValidationError(
                f"{case_id} 的 gold_sql 不安全：{exc}"
            ) from exc

        cases.append(
            EvaluationCase(
                id=record["id"],
                difficulty=difficulty,
                category=record["category"].strip(),
                question=record["question"].strip(),
                gold_sql=safe_gold_sql,
                order_sensitive=record["order_sensitive"],
            )
        )

    difficulty_counts = Counter(case.difficulty for case in cases)
    expected_counts = {difficulty: 10 for difficulty in ALLOWED_DIFFICULTIES}
    if difficulty_counts != expected_counts:
        raise DatasetValidationError(
            f"难度分布必须为 easy/medium/hard 各 10 条，实际为 {dict(difficulty_counts)}"
        )

    return cases


def _validate_field_types(case_id: object, record: dict) -> None:
    string_fields = ("id", "difficulty", "category", "question", "gold_sql")
    for field_name in string_fields:
        if type(record[field_name]) is not str:
            raise DatasetValidationError(f"{case_id} 的 {field_name} 必须是字符串")

    if record["difficulty"] not in ALLOWED_DIFFICULTIES:
        raise DatasetValidationError(f"{case_id} 的 difficulty 不受支持")
    if type(record["order_sensitive"]) is not bool:
        raise DatasetValidationError(f"{case_id} 的 order_sensitive 必须是布尔值")

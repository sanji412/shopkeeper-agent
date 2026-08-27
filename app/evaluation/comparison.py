"""Normalize and compare Text-to-SQL execution results."""

import json
import re
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal

from app.evaluation.models import ComparisonResult

_NUMERIC_TEXT = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?\Z")
_INTEGER_TEXT = re.compile(r"-?(?:0|[1-9]\d*)\Z")


def normalize_scalar(value: object) -> object:
    """Convert database and JSON scalar values into a stable representation."""

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return ("integer", value)
    if isinstance(value, str):
        numeric_text = value.strip()
        if _INTEGER_TEXT.fullmatch(numeric_text):
            return ("integer", int(numeric_text))
        if _NUMERIC_TEXT.fullmatch(numeric_text):
            return _normalize_decimal(Decimal(numeric_text))
    if isinstance(value, Decimal):
        if value.as_tuple().exponent >= 0:
            return ("integer", int(value))
        return _normalize_decimal(value)
    if isinstance(value, float):
        return _normalize_decimal(Decimal(str(value)))
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    return str(value)


def compare_results(
    expected: list[dict], actual: list[dict], order_sensitive: bool
) -> ComparisonResult:
    """Compare result values independently from their output aliases."""

    expected_values = _normalized_rows(expected)
    actual_values = _normalized_rows(actual)
    if not order_sensitive:
        expected_values.sort(key=_canonical_row_key)
        actual_values.sort(key=_canonical_row_key)

    expected_schema = [tuple(row.keys()) for row in expected]
    actual_schema = [tuple(row.keys()) for row in actual]

    return ComparisonResult(
        execution_match=expected_values == actual_values,
        schema_match=expected_schema == actual_schema,
    )


def _normalized_rows(rows: list[dict]) -> list[tuple[object, ...]]:
    return [tuple(normalize_scalar(value) for value in row.values()) for row in rows]


def _canonical_row_key(row: tuple[object, ...]) -> str:
    return json.dumps(row, ensure_ascii=False, default=str)


def _normalize_decimal(value: Decimal) -> tuple[str, str]:
    return (
        "decimal",
        str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
    )

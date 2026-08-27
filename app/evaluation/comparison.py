"""Normalize and compare Text-to-SQL execution results."""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal

from app.evaluation.models import ComparisonResult

_NUMERIC_TEXT = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?\Z")
_INTEGER_TEXT = re.compile(r"-?(?:0|[1-9]\d*)\Z")


@dataclass(frozen=True, eq=False)
class _NormalizedNumber:
    value: Decimal
    strict_integer: bool

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _NormalizedNumber):
            return NotImplemented
        if self.value == other.value:
            return True
        if self.strict_integer or other.strict_integer:
            return False
        return _rounded_decimal(self.value) == _rounded_decimal(other.value)

    def __str__(self) -> str:
        value = self.value if self.strict_integer else _rounded_decimal(self.value)
        return f"number:{value.normalize()}"


def normalize_scalar(value: object) -> object:
    """Convert database and JSON scalar values into a stable representation."""

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return _NormalizedNumber(Decimal(value), strict_integer=True)
    if isinstance(value, str):
        numeric_text = value.strip()
        if _INTEGER_TEXT.fullmatch(numeric_text):
            return _NormalizedNumber(
                Decimal(numeric_text), strict_integer=True
            )
        if _NUMERIC_TEXT.fullmatch(numeric_text):
            return _NormalizedNumber(
                Decimal(numeric_text), strict_integer=False
            )
    if isinstance(value, Decimal):
        return _NormalizedNumber(value, strict_integer=False)
    if isinstance(value, float):
        return _NormalizedNumber(Decimal(str(value)), strict_integer=False)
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
    else:
        expected_values = _sort_equal_order_groups(expected_values)
        actual_values = _sort_equal_order_groups(actual_values)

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


def _sort_equal_order_groups(
    rows: list[tuple[object, ...]],
) -> list[tuple[object, ...]]:
    """Ignore unspecified row order when the final sort value is tied."""

    normalized: list[tuple[object, ...]] = []
    start = 0
    while start < len(rows):
        if not rows[start]:
            normalized.append(rows[start])
            start += 1
            continue

        end = start + 1
        while end < len(rows) and rows[end][-1] == rows[start][-1]:
            end += 1
        normalized.extend(sorted(rows[start:end], key=_canonical_row_key))
        start = end
    return normalized


def _rounded_decimal(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

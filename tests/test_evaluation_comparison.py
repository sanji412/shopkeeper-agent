from datetime import date
from decimal import Decimal

from app.evaluation.comparison import compare_results, normalize_scalar


def test_numeric_values_match_after_two_decimal_normalization():
    result = compare_results(
        [{"销售额": 100.004}],
        [{"总销售额": Decimal("100.00")}],
        order_sensitive=False,
    )

    assert result.execution_match is True
    assert result.schema_match is False


def test_numeric_database_value_matches_numeric_json_string():
    result = compare_results(
        [{"商品总销量": Decimal("622")}],
        [{"商品总销量": "622"}],
        order_sensitive=False,
    )

    assert result.execution_match is True


def test_integer_count_does_not_match_nearby_decimal_value():
    result = compare_results(
        [{"订单数": 100}],
        [{"订单数": 100.004}],
        order_sensitive=False,
    )

    assert result.execution_match is False


def test_exactly_equal_integer_and_decimal_representations_match():
    assert compare_results(
        [{"订单数": 100}],
        [{"订单数": 100.0}],
        order_sensitive=False,
    ).execution_match
    assert compare_results(
        [{"订单数": 100}],
        [{"订单数": Decimal("100.00")}],
        order_sensitive=False,
    ).execution_match


def test_unordered_rows_match_when_order_is_not_sensitive():
    expected = [
        {"大区": "华北", "销售额": 20},
        {"大区": "华东", "销售额": 30},
    ]
    actual = list(reversed(expected))

    assert compare_results(expected, actual, False).execution_match is True


def test_ordered_rows_fail_when_order_differs():
    expected = [
        {"商品": "A", "销售额": 20},
        {"商品": "B", "销售额": 10},
    ]
    actual = list(reversed(expected))

    assert compare_results(expected, actual, True).execution_match is False


def test_ordered_rows_allow_reordering_inside_equal_sort_value_group():
    expected = [
        {"商品": "A", "销售额": 20},
        {"商品": "B", "销售额": 20},
        {"商品": "C", "销售额": 10},
    ]
    actual = [
        {"商品": "B", "销售额": 20},
        {"商品": "A", "销售额": 20},
        {"商品": "C", "销售额": 10},
    ]

    assert compare_results(expected, actual, True).execution_match is True


def test_different_row_or_column_counts_fail():
    assert not compare_results(
        [{"a": 1}], [{"a": 1}, {"a": 2}], False
    ).execution_match
    assert not compare_results(
        [{"a": 1, "b": 2}], [{"x": 1}], False
    ).execution_match


def test_date_none_and_boolean_values_are_stable():
    expected = [{"日期": date(2025, 1, 1), "缺失": None, "有效": True}]
    actual = [{"date": "2025-01-01", "missing": None, "valid": True}]

    result = compare_results(expected, actual, order_sensitive=False)

    assert result.execution_match is True
    assert normalize_scalar(True) is True


def test_empty_results_match_each_other():
    result = compare_results([], [], order_sensitive=False)

    assert result.execution_match is True
    assert result.schema_match is True

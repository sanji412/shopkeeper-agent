import pytest

from app.security.sql_guard import SQLGuard, UnsafeSQLError

ALLOWED_TABLES = {"fact_order", "dim_region"}


def test_prepare_accepts_read_only_query_and_adds_limit():
    prepared = SQLGuard(max_rows=200).prepare(
        "SELECT region_id, SUM(order_amount) FROM fact_order GROUP BY region_id",
        allowed_tables=ALLOWED_TABLES,
    )

    assert prepared.upper().endswith("LIMIT 200")


def test_prepare_preserves_stricter_existing_limit():
    prepared = SQLGuard(max_rows=200).prepare(
        "SELECT * FROM fact_order LIMIT 10",
        allowed_tables=ALLOWED_TABLES,
    )

    assert prepared.upper().endswith("LIMIT 10")
    assert prepared.upper().count("LIMIT") == 1


def test_prepare_caps_existing_limit_that_is_too_large():
    prepared = SQLGuard(max_rows=200).prepare(
        "SELECT * FROM fact_order LIMIT 1000",
        allowed_tables=ALLOWED_TABLES,
    )

    assert prepared.upper().endswith("LIMIT 200")
    assert prepared.upper().count("LIMIT") == 1


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM fact_order",
        "UPDATE fact_order SET order_amount = 0",
        "SELECT * FROM fact_order; DROP TABLE fact_order",
        "SHOW TABLES",
        "SELECT * FROM fact_order INTO OUTFILE '/tmp/orders.csv'",
        "SELECT SLEEP(10) FROM fact_order",
    ],
)
def test_prepare_rejects_unsafe_sql(sql: str):
    with pytest.raises(UnsafeSQLError):
        SQLGuard().prepare(sql, allowed_tables=ALLOWED_TABLES)


def test_prepare_rejects_table_outside_retrieved_context():
    with pytest.raises(UnsafeSQLError, match="secret_table"):
        SQLGuard().prepare(
            "SELECT * FROM secret_table",
            allowed_tables=ALLOWED_TABLES,
        )


def test_prepare_allows_cte_that_only_reads_allowed_tables():
    prepared = SQLGuard(max_rows=200).prepare(
        "WITH totals AS (SELECT region_id, SUM(order_amount) amount "
        "FROM fact_order GROUP BY region_id) "
        "SELECT * FROM totals",
        allowed_tables=ALLOWED_TABLES,
    )

    assert "WITH totals AS" in prepared
    assert prepared.upper().endswith("LIMIT 200")


def test_prepare_does_not_let_cte_name_hide_a_forbidden_physical_table():
    with pytest.raises(UnsafeSQLError, match="secret_table"):
        SQLGuard().prepare(
            "WITH secret_table AS (SELECT * FROM secret_table) "
            "SELECT * FROM secret_table",
            allowed_tables=ALLOWED_TABLES,
        )

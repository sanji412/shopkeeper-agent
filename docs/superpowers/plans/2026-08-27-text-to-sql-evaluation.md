# Text-to-SQL End-to-End Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible 30-case Text-to-SQL evaluation suite that calls the real SSE API, compares Agent results with trusted SQL results, and publishes accuracy, latency, correction, and failure metrics.

**Architecture:** A strict JSON dataset feeds a sequential async runner. The runner executes each trusted SQL query through the existing DW repository, calls `/api/query` through a focused SSE client, compares normalized result rows, aggregates metrics, and writes timestamped JSON plus a tracked Markdown report. Pure comparison, parsing, validation, metric, and report units are tested without calling Docker or DeepSeek.

**Tech Stack:** Python 3.14, dataclasses, SQLGlot, HTTPX, SQLAlchemy async, pytest, Ruff, existing FastAPI/LangGraph/SSE stack.

## Global Constraints

- The dataset contains exactly 30 cases: 10 `easy`, 10 `medium`, and 10 `hard`.
- Evaluation is sequential; no concurrent model calls are introduced.
- Default case timeout is 120 seconds.
- Gold SQL is a single read-only query and must pass the existing `SQLGuard` against `fact_order`, `dim_region`, `dim_customer`, `dim_product`, and `dim_date`.
- Main correctness uses result-value equivalence; schema equality is reported separately.
- Integer values remain exact; floating-point and decimal values are compared after rounding to two decimal places.
- `order_sensitive=true` preserves row order; otherwise rows are canonically sorted.
- Unit tests never call DeepSeek, the HTTP API, or Docker.
- Agent mistakes are evaluation results and do not abort the run; invalid datasets, unavailable infrastructure, and report-write failures are infrastructure errors.
- Reports never contain API keys, full prompts, or environment secrets.

---

## File Map

- Create `evals/cases.json`: the fixed 30-case benchmark.
- Create `app/evaluation/models.py`: shared dataclasses and difficulty type.
- Create `app/evaluation/dataset.py`: strict dataset loading and gold-SQL validation.
- Create `app/evaluation/comparison.py`: scalar/row normalization and comparison.
- Create `app/evaluation/sse.py`: incremental SSE parser and HTTP Agent client.
- Create `app/evaluation/metrics.py`: aggregate metrics and percentile calculation.
- Create `app/evaluation/report.py`: JSON and Markdown serialization.
- Create `app/evaluation/runner.py`: sequential orchestration with injected dependencies.
- Create `app/scripts/run_evaluation.py`: CLI, DW session lifecycle, and exit behavior.
- Modify `pyproject.toml` and `uv.lock`: declare HTTPX as a direct dependency.
- Modify `.gitignore`: ignore timestamped JSON result files while retaining Markdown.
- Modify `README.md`: document the benchmark command and link the latest report.
- Create `tests/test_evaluation_dataset.py`.
- Create `tests/test_evaluation_comparison.py`.
- Create `tests/test_evaluation_sse.py`.
- Create `tests/test_evaluation_metrics.py`.
- Create `tests/test_evaluation_report.py`.
- Create `tests/test_evaluation_runner.py`.

---

### Task 1: Evaluation Models, Dataset Validation, and 30 Gold Cases

**Files:**
- Create: `app/evaluation/__init__.py`
- Create: `app/evaluation/models.py`
- Create: `app/evaluation/dataset.py`
- Create: `evals/cases.json`
- Test: `tests/test_evaluation_dataset.py`

**Interfaces:**
- Produces: `EvaluationCase`, `AgentRun`, `ComparisonResult`, `CaseResult`, `EvaluationSummary`, `EvaluationRun` dataclasses.
- Produces: `load_cases(path: Path) -> list[EvaluationCase]`.
- Consumes: `SQLGuard.prepare(sql, allowed_tables)`.

- [ ] **Step 1: Write failing dataset tests**

Create tests that load the real dataset and assert all structural invariants, plus temporary invalid datasets:

```python
from collections import Counter
import json
from pathlib import Path

import pytest

from app.evaluation.dataset import DatasetValidationError, load_cases


def test_real_dataset_contains_balanced_30_cases():
    cases = load_cases(Path("evals/cases.json"))
    assert len(cases) == 30
    assert Counter(case.difficulty for case in cases) == {
        "easy": 10,
        "medium": 10,
        "hard": 10,
    }
    assert len({case.id for case in cases}) == 30


def test_dataset_rejects_duplicate_ids(tmp_path):
    records = [_case("easy-01", "easy") for _ in range(30)]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="重复"):
        load_cases(path)


def test_dataset_rejects_non_read_only_gold_sql(tmp_path):
    records = _balanced_records()
    records[0]["gold_sql"] = "DELETE FROM fact_order"
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="easy-01"):
        load_cases(path)
```

The test file defines `_case` and `_balanced_records` helpers that generate otherwise-valid 10/10/10 records with unique IDs and `SELECT COUNT(*) FROM fact_order`.

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_dataset.py -q
```

Expected: collection fails because `app.evaluation.dataset` does not exist.

- [ ] **Step 3: Implement dataclasses and strict loader**

`models.py` defines these exact fields:

```python
from dataclasses import dataclass, field
from typing import Literal

Difficulty = Literal["easy", "medium", "hard"]


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    difficulty: Difficulty
    category: str
    question: str
    gold_sql: str
    order_sensitive: bool


@dataclass(frozen=True)
class AgentRun:
    events: list[dict]
    result: list[dict] | None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def corrected(self) -> bool:
        return any(
            event.get("type") == "progress" and event.get("step") == "校正SQL"
            for event in self.events
        )


@dataclass(frozen=True)
class ComparisonResult:
    execution_match: bool
    schema_match: bool


@dataclass
class CaseResult:
    case_id: str
    difficulty: Difficulty
    category: str
    question: str
    success: bool
    execution_match: bool
    schema_match: bool
    corrected: bool
    latency_ms: float
    expected_result: list[dict] = field(default_factory=list)
    actual_result: list[dict] | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class EvaluationSummary:
    total_cases: int
    completed_cases: int
    execution_success_rate: float
    execution_accuracy: float
    schema_match_rate: float
    accuracy_by_difficulty: dict[str, float]
    accuracy_by_category: dict[str, float]
    average_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    correction_rate: float
    failure_reasons: dict[str, int]


@dataclass(frozen=True)
class EvaluationRun:
    started_at: str
    model_name: str
    endpoint: str
    summary: EvaluationSummary
    cases: list[CaseResult]
```

`dataset.py` must:

1. Parse a top-level JSON list.
2. Require exactly the six fields from `EvaluationCase` with correct primitive types.
3. Require exactly 30 cases, unique IDs matching `^(easy|medium|hard)-\\d{2}$`, and a 10/10/10 split.
4. Reject blank category, question, or SQL.
5. Pass each gold SQL through `SQLGuard(max_rows=200)` with the five-table allowlist and store the normalized SQL in the returned case.
6. Wrap JSON, field, and SQL errors in `DatasetValidationError` with the case ID where available.

- [ ] **Step 4: Add all 30 benchmark records**

Create `evals/cases.json` from the following exact case definitions. Every SQL aliases selected output columns in Chinese so schema comparison remains meaningful.

Easy cases:

1. `easy-01`, aggregation: “统计所有订单的销售总额” — `SELECT SUM(order_amount) AS 销售总额 FROM fact_order`
2. `easy-02`, aggregation: “统计所有订单的商品总销量” — `SELECT SUM(order_quantity) AS 商品总销量 FROM fact_order`
3. `easy-03`, aggregation: “统计订单总数” — `SELECT COUNT(*) AS 订单总数 FROM fact_order`
4. `easy-04`, aggregation: “统计平均每笔订单的销售额” — `SELECT AVG(order_amount) AS 平均订单销售额 FROM fact_order`
5. `easy-05`, aggregation: “查询单笔订单的最高销售额” — `SELECT MAX(order_amount) AS 最高销售额 FROM fact_order`
6. `easy-06`, aggregation: “查询单笔订单的最低销售额” — `SELECT MIN(order_amount) AS 最低销售额 FROM fact_order`
7. `easy-07`, distinct_count: “统计产生过订单的客户数量” — `SELECT COUNT(DISTINCT customer_id) AS 客户数量 FROM fact_order`
8. `easy-08`, distinct_count: “统计有销售记录的商品数量” — `SELECT COUNT(DISTINCT product_id) AS 商品数量 FROM fact_order`
9. `easy-09`, time_filter: “统计 2025 年 1 月的销售总额” — `SELECT SUM(order_amount) AS 销售总额 FROM fact_order WHERE date_id BETWEEN 20250101 AND 20250131`
10. `easy-10`, filter: “统计销售额大于等于 5000 元的订单数量” — `SELECT COUNT(*) AS 订单数量 FROM fact_order WHERE order_amount >= 5000`

Medium cases:

1. `medium-01`, group_by: “统计各大区的销售总额，并按销售总额从高到低排序” — `SELECT r.region_name AS 大区, SUM(f.order_amount) AS 销售总额 FROM fact_order f JOIN dim_region r ON f.region_id = r.region_id GROUP BY r.region_name ORDER BY 销售总额 DESC`; order-sensitive.
2. `medium-02`, group_by: “统计各商品品类的销量和销售额，并按销售额从高到低排序” — `SELECT p.category AS 商品品类, SUM(f.order_quantity) AS 销量, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_product p ON f.product_id = p.product_id GROUP BY p.category ORDER BY 销售额 DESC`; order-sensitive.
3. `medium-03`, ranking: “查询销售额最高的前 5 个商品” — `SELECT p.product_name AS 商品名称, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_product p ON f.product_id = p.product_id GROUP BY p.product_id, p.product_name ORDER BY 销售额 DESC, p.product_name ASC LIMIT 5`; order-sensitive.
4. `medium-04`, group_by: “按会员等级统计订单数和销售额” — `SELECT c.member_level AS 会员等级, COUNT(*) AS 订单数, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_customer c ON f.customer_id = c.customer_id GROUP BY c.member_level ORDER BY c.member_level`; order-sensitive.
5. `medium-05`, group_by: “按客户性别统计销售总额” — `SELECT c.gender AS 性别, SUM(f.order_amount) AS 销售总额 FROM fact_order f JOIN dim_customer c ON f.customer_id = c.customer_id GROUP BY c.gender ORDER BY c.gender`; order-sensitive.
6. `medium-06`, ranking: “查询销售额最高的前 3 个品牌” — `SELECT p.brand AS 品牌, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_product p ON f.product_id = p.product_id GROUP BY p.brand ORDER BY 销售额 DESC, p.brand ASC LIMIT 3`; order-sensitive.
7. `medium-07`, group_by: “按省份统计销售总额，并从高到低排序” — `SELECT r.province AS 省份, SUM(f.order_amount) AS 销售总额 FROM fact_order f JOIN dim_region r ON f.region_id = r.region_id GROUP BY r.province ORDER BY 销售总额 DESC`; order-sensitive.
8. `medium-08`, time_filter: “统计 2025 年 3 月各商品品类的销售额” — `SELECT p.category AS 商品品类, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_product p ON f.product_id = p.product_id WHERE f.date_id BETWEEN 20250301 AND 20250331 GROUP BY p.category ORDER BY p.category`; order-sensitive.
9. `medium-09`, time_filter: “按月份统计 2025 年第一季度的销售总额” — `SELECT d.month AS 月份, SUM(f.order_amount) AS 销售总额 FROM fact_order f JOIN dim_date d ON f.date_id = d.date_id WHERE d.year = 2025 AND d.quarter = 'Q1' GROUP BY d.month ORDER BY d.month`; order-sensitive.
10. `medium-10`, group_by: “按会员等级统计平均订单销售额” — `SELECT c.member_level AS 会员等级, AVG(f.order_amount) AS 平均订单销售额 FROM fact_order f JOIN dim_customer c ON f.customer_id = c.customer_id GROUP BY c.member_level ORDER BY c.member_level`; order-sensitive.

Hard cases:

1. `hard-01`, multi_dimension: “统计各大区、各商品品类的销售总额” — `SELECT r.region_name AS 大区, p.category AS 商品品类, SUM(f.order_amount) AS 销售总额 FROM fact_order f JOIN dim_region r ON f.region_id = r.region_id JOIN dim_product p ON f.product_id = p.product_id GROUP BY r.region_name, p.category ORDER BY r.region_name, p.category`; order-sensitive.
2. `hard-02`, multi_dimension: “按会员等级和大区统计订单数与销售额” — `SELECT c.member_level AS 会员等级, r.region_name AS 大区, COUNT(*) AS 订单数, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_customer c ON f.customer_id = c.customer_id JOIN dim_region r ON f.region_id = r.region_id GROUP BY c.member_level, r.region_name ORDER BY c.member_level, r.region_name`; order-sensitive.
3. `hard-03`, ranking: “查询华东地区 2025 年 3 月销售额最高的前 5 个商品” — `SELECT p.product_name AS 商品名称, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_region r ON f.region_id = r.region_id JOIN dim_product p ON f.product_id = p.product_id WHERE r.region_name = '华东' AND f.date_id BETWEEN 20250301 AND 20250331 GROUP BY p.product_id, p.product_name ORDER BY 销售额 DESC, p.product_name ASC LIMIT 5`; order-sensitive.
4. `hard-04`, multi_dimension: “统计女性客户购买各商品品类的销量和销售额” — `SELECT p.category AS 商品品类, SUM(f.order_quantity) AS 销量, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_customer c ON f.customer_id = c.customer_id JOIN dim_product p ON f.product_id = p.product_id WHERE c.gender = '女' GROUP BY p.category ORDER BY p.category`; order-sensitive.
5. `hard-05`, time_filter: “按月份和大区统计 2025 年第一季度销售额” — `SELECT d.month AS 月份, r.region_name AS 大区, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_date d ON f.date_id = d.date_id JOIN dim_region r ON f.region_id = r.region_id WHERE d.year = 2025 AND d.quarter = 'Q1' GROUP BY d.month, r.region_name ORDER BY d.month, r.region_name`; order-sensitive.
6. `hard-06`, multi_dimension: “按品牌和会员等级统计销售总额” — `SELECT p.brand AS 品牌, c.member_level AS 会员等级, SUM(f.order_amount) AS 销售总额 FROM fact_order f JOIN dim_product p ON f.product_id = p.product_id JOIN dim_customer c ON f.customer_id = c.customer_id GROUP BY p.brand, c.member_level ORDER BY p.brand, c.member_level`; order-sensitive.
7. `hard-07`, ranking: “查询北京市销售额最高的前 3 个商品” — `SELECT p.product_name AS 商品名称, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_region r ON f.region_id = r.region_id JOIN dim_product p ON f.product_id = p.product_id WHERE r.province = '北京市' GROUP BY p.product_id, p.product_name ORDER BY 销售额 DESC, p.product_name ASC LIMIT 3`; order-sensitive.
8. `hard-08`, ranking: “查询每个大区销售额最高的品牌” — `WITH brand_sales AS (SELECT r.region_name AS 大区, p.brand AS 品牌, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_region r ON f.region_id = r.region_id JOIN dim_product p ON f.product_id = p.product_id GROUP BY r.region_name, p.brand), ranked AS (SELECT 大区, 品牌, 销售额, ROW_NUMBER() OVER (PARTITION BY 大区 ORDER BY 销售额 DESC, 品牌 ASC) AS rn FROM brand_sales) SELECT 大区, 品牌, 销售额 FROM ranked WHERE rn = 1 ORDER BY 大区`; order-sensitive.
9. `hard-09`, multi_dimension: “按月份和商品品类统计 2025 年第一季度的销量与销售额” — `SELECT d.month AS 月份, p.category AS 商品品类, SUM(f.order_quantity) AS 销量, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_date d ON f.date_id = d.date_id JOIN dim_product p ON f.product_id = p.product_id WHERE d.year = 2025 AND d.quarter = 'Q1' GROUP BY d.month, p.category ORDER BY d.month, p.category`; order-sensitive.
10. `hard-10`, multi_dimension: “统计黄金和铂金会员在各省份的订单数和销售额，并按销售额从高到低排序” — `SELECT r.province AS 省份, COUNT(*) AS 订单数, SUM(f.order_amount) AS 销售额 FROM fact_order f JOIN dim_customer c ON f.customer_id = c.customer_id JOIN dim_region r ON f.region_id = r.region_id WHERE c.member_level IN ('黄金', '铂金') GROUP BY r.province ORDER BY 销售额 DESC, r.province ASC`; order-sensitive.

- [ ] **Step 5: Verify GREEN and run the full existing suite**

Run:

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_dataset.py -q
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest -q
```

Expected: dataset tests pass and all existing tests remain green.

- [ ] **Step 6: Commit**

```bash
git add app/evaluation evals/cases.json tests/test_evaluation_dataset.py
git commit -m "feat: add graded text-to-sql dataset"
```

---

### Task 2: Result Normalization and Equivalence Comparison

**Files:**
- Create: `app/evaluation/comparison.py`
- Test: `tests/test_evaluation_comparison.py`

**Interfaces:**
- Consumes: `ComparisonResult` from `app.evaluation.models`.
- Produces: `compare_results(expected: list[dict], actual: list[dict], order_sensitive: bool) -> ComparisonResult`.

- [ ] **Step 1: Write failing comparison tests**

Cover numeric tolerance, aliases, unordered rows, strict ordering, and shape mismatches:

```python
from app.evaluation.comparison import compare_results


def test_numeric_values_match_after_two_decimal_normalization():
    result = compare_results(
        [{"销售额": 100.004}],
        [{"总销售额": 100.0}],
        order_sensitive=False,
    )
    assert result.execution_match is True
    assert result.schema_match is False


def test_unordered_rows_match_when_order_is_not_sensitive():
    expected = [{"大区": "华北", "销售额": 20}, {"大区": "华东", "销售额": 30}]
    actual = list(reversed(expected))
    assert compare_results(expected, actual, False).execution_match is True


def test_ordered_rows_fail_when_order_differs():
    expected = [{"商品": "A", "销售额": 20}, {"商品": "B", "销售额": 10}]
    actual = list(reversed(expected))
    assert compare_results(expected, actual, True).execution_match is False


def test_different_row_or_column_counts_fail():
    assert not compare_results([{"a": 1}], [{"a": 1}, {"a": 2}], False).execution_match
    assert not compare_results([{"a": 1, "b": 2}], [{"x": 1}], False).execution_match
```

- [ ] **Step 2: Run and verify RED**

Run `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_comparison.py -q`.

Expected: import failure for the missing comparison module.

- [ ] **Step 3: Implement comparison**

Implement:

```python
def normalize_scalar(value: object) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)):
        return str(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    return str(value)


def compare_results(expected, actual, order_sensitive):
    expected_values = [tuple(normalize_scalar(value) for value in row.values()) for row in expected]
    actual_values = [tuple(normalize_scalar(value) for value in row.values()) for row in actual]
    if not order_sensitive:
        expected_values.sort(key=_canonical_row_key)
        actual_values.sort(key=_canonical_row_key)
    expected_schema = [tuple(row.keys()) for row in expected]
    actual_schema = [tuple(row.keys()) for row in actual]
    return ComparisonResult(
        execution_match=expected_values == actual_values,
        schema_match=expected_schema == actual_schema,
    )
```

`_canonical_row_key` returns `json.dumps(row, ensure_ascii=False, default=str)` so mixed scalar types sort deterministically.

- [ ] **Step 4: Verify GREEN, format, and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_comparison.py -q
UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check app/evaluation/comparison.py tests/test_evaluation_comparison.py
git add app/evaluation/comparison.py tests/test_evaluation_comparison.py
git commit -m "feat: compare text-to-sql execution results"
```

---

### Task 3: Incremental SSE Parser and Agent HTTP Client

**Files:**
- Create: `app/evaluation/sse.py`
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Test: `tests/test_evaluation_sse.py`

**Interfaces:**
- Consumes: `AgentRun` from `app.evaluation.models`.
- Produces: `SSEParser.feed(chunk: str) -> list[dict]` and `SSEParser.finish() -> list[dict]`.
- Produces: `AgentClient(endpoint: str, timeout_seconds: float)` and `await AgentClient.query(question: str) -> AgentRun`.

- [ ] **Step 1: Write failing parser tests**

```python
import pytest

from app.evaluation.sse import SSEParseError, SSEParser


def test_parser_handles_network_chunks_and_multiple_events():
    parser = SSEParser()
    events = []
    events += parser.feed('data: {"type":"progress","step":"生成')
    events += parser.feed('SQL","status":"success"}\n\n')
    events += parser.feed('data: {"type":"result","data":[{"销售额":10}]}\n\n')
    events += parser.finish()
    assert [event["type"] for event in events] == ["progress", "result"]


def test_parser_rejects_invalid_json_event():
    parser = SSEParser()
    with pytest.raises(SSEParseError):
        parser.feed("data: not-json\n\n")


def test_finish_flushes_last_event_without_blank_line():
    parser = SSEParser()
    parser.feed('data: {"type":"error","message":"bad"}')
    assert parser.finish() == [{"type": "error", "message": "bad"}]
```

- [ ] **Step 2: Run and verify RED**

Run `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_sse.py -q`.

Expected: import failure for the missing SSE module.

- [ ] **Step 3: Declare HTTPX and implement parser/client**

Add `"httpx>=0.28.0"` to production dependencies and run:

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv sync
```

The incremental parser maintains a raw chunk buffer and SSE `data:` lines. It dispatches an event on a blank line and JSON-decodes joined data lines.

`AgentClient.query` uses one reusable `httpx.AsyncClient`:

```python
async with self.client.stream(
    "POST",
    self.endpoint,
    json={"query": question},
    headers={"Accept": "text/event-stream"},
) as response:
    response.raise_for_status()
    async for chunk in response.aiter_text():
        events.extend(parser.feed(chunk))
events.extend(parser.finish())
```

It returns the last `result` event as `AgentRun.result`, returns an Agent `error` event as `error_type="agent_error"`, and uses `error_type="missing_result"` when the stream ends without either. HTTP errors and timeouts become `http_error` and `timeout`; invalid SSE becomes `sse_parse_error`. The class implements async context-manager methods to close the HTTP client.

- [ ] **Step 4: Verify GREEN and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_sse.py -q
UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check app/evaluation/sse.py tests/test_evaluation_sse.py
git add app/evaluation/sse.py tests/test_evaluation_sse.py pyproject.toml uv.lock
git commit -m "feat: add streaming agent evaluation client"
```

---

### Task 4: Metric Aggregation

**Files:**
- Create: `app/evaluation/metrics.py`
- Test: `tests/test_evaluation_metrics.py`

**Interfaces:**
- Consumes: `list[CaseResult]`.
- Produces: `summarize(results: list[CaseResult]) -> EvaluationSummary`.

- [ ] **Step 1: Write failing metric tests**

Build four fixed `CaseResult` objects spanning easy/medium, successes, mismatch, correction, and an error. Assert:

```python
summary = summarize(results)
assert summary.total_cases == 4
assert summary.completed_cases == 3
assert summary.execution_success_rate == 0.75
assert summary.execution_accuracy == 0.5
assert summary.schema_match_rate == 0.25
assert summary.accuracy_by_difficulty == {"easy": 1.0, "medium": 0.0}
assert summary.average_latency_ms == 250.0
assert summary.p50_latency_ms == 250.0
assert summary.p95_latency_ms == 385.0
assert summary.correction_rate == 0.25
assert summary.failure_reasons == {"result_mismatch": 1, "timeout": 1}
```

- [ ] **Step 2: Run and verify RED**

Run `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_metrics.py -q`.

Expected: import failure for the missing metrics module.

- [ ] **Step 3: Implement metrics**

Implement `_rate(numerator, denominator)` with a zero-denominator result of `0.0`, round rates to four decimals, and implement linear interpolation:

```python
def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile_value
    lower = floor(position)
    upper = ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
```

Failures use `result.error_type` when present; a completed but incorrect result uses `result_mismatch`. Schema-only mismatches do not enter `failure_reasons` when execution values match.

- [ ] **Step 4: Verify GREEN and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_metrics.py -q
git add app/evaluation/metrics.py tests/test_evaluation_metrics.py
git commit -m "feat: aggregate agent evaluation metrics"
```

---

### Task 5: Sequential Evaluation Runner

**Files:**
- Create: `app/evaluation/runner.py`
- Test: `tests/test_evaluation_runner.py`

**Interfaces:**
- Consumes: cases, a repository with `await run(sql)`, an Agent client with `await query(question)`, and the comparison/metric functions.
- Produces: `await run_evaluation(cases, repository, agent_client, model_name, endpoint, progress_callback=None) -> EvaluationRun`.

- [ ] **Step 1: Write failing runner tests with small fakes**

Use a `FakeRepository` that maps gold SQL to result rows and a `FakeAgentClient` that maps questions to `AgentRun`. Test that:

- cases execute sequentially in input order;
- a result match sets success and execution/schema flags;
- an Agent error is recorded and the next case still runs;
- a repository exception becomes `gold_sql_error`, the run continues, and `EvaluationRun` contains every input case;
- latency is non-negative and the summary is calculated from all cases.

Representative assertion:

```python
run = asyncio.run(
    run_evaluation(cases, repository, client, "deepseek-chat", "http://test/api/query")
)
assert [result.case_id for result in run.cases] == ["easy-01", "easy-02"]
assert run.cases[0].execution_match is True
assert run.cases[1].error_type == "agent_error"
assert client.questions == [case.question for case in cases]
```

- [ ] **Step 2: Run and verify RED**

Run `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_runner.py -q`.

Expected: import failure for the missing runner.

- [ ] **Step 3: Implement sequential runner**

For every case:

```python
started = perf_counter()
try:
    expected = await repository.run(case.gold_sql)
except Exception as exc:
    result = CaseResult(
        case_id=case.id,
        difficulty=case.difficulty,
        category=case.category,
        question=case.question,
        success=False,
        execution_match=False,
        schema_match=False,
        corrected=False,
        latency_ms=0.0,
        expected_result=[],
        actual_result=None,
        error_type="gold_sql_error",
        error_message=str(exc),
    )
else:
    agent_run = await agent_client.query(case.question)
    comparison = (
        compare_results(expected, agent_run.result, case.order_sensitive)
        if agent_run.result is not None
        else ComparisonResult(False, False)
    )
    result = CaseResult(
        case_id=case.id,
        difficulty=case.difficulty,
        category=case.category,
        question=case.question,
        success=agent_run.result is not None,
        execution_match=comparison.execution_match,
        schema_match=comparison.schema_match,
        corrected=agent_run.corrected,
        latency_ms=0.0,
        expected_result=expected,
        actual_result=agent_run.result,
        error_type=agent_run.error_type,
        error_message=agent_run.error_message,
    )
result.latency_ms = round((perf_counter() - started) * 1000, 2)
```

Append every result, invoke `progress_callback(completed, total, result)` when provided, and return an `EvaluationRun` with a UTC ISO timestamp and `summarize(results)`.

- [ ] **Step 4: Verify GREEN and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_runner.py -q
git add app/evaluation/runner.py tests/test_evaluation_runner.py
git commit -m "feat: run sequential text-to-sql evaluations"
```

---

### Task 6: JSON and Markdown Reports

**Files:**
- Create: `app/evaluation/report.py`
- Modify: `.gitignore`
- Test: `tests/test_evaluation_report.py`

**Interfaces:**
- Consumes: `EvaluationRun`.
- Produces: `write_reports(run, output_dir: Path, report_path: Path) -> tuple[Path, Path]`.

- [ ] **Step 1: Write failing report tests**

Construct one small `EvaluationRun`, write into `tmp_path`, and assert:

```python
json_path, markdown_path = write_reports(run, tmp_path / "results", tmp_path / "latest.md")
payload = json.loads(json_path.read_text(encoding="utf-8"))
markdown = markdown_path.read_text(encoding="utf-8")
assert payload["summary"]["execution_accuracy"] == 0.5
assert "Text-to-SQL 评测报告" in markdown
assert "easy" in markdown
assert "失败用例" in markdown
assert "sk-" not in json_path.read_text(encoding="utf-8")
assert "sk-" not in markdown
```

- [ ] **Step 2: Run and verify RED**

Run `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_report.py -q`.

Expected: import failure for the missing report module.

- [ ] **Step 3: Implement report serialization**

Use `dataclasses.asdict`, create directories with `Path.mkdir(parents=True, exist_ok=True)`, name raw output `eval-YYYYMMDDTHHMMSSZ.json`, and write UTF-8 JSON with indentation.

Markdown contains:

1. title and UTC run time;
2. model and endpoint;
3. overall metric table;
4. accuracy-by-difficulty table;
5. accuracy-by-category table;
6. failure-reason table;
7. failed-case table with ID, question, error type, and a bounded error message;
8. statement that values come from one real sequential run.

Before serialization, reject output containing strings that match `sk-[A-Za-z0-9_-]{8,}` by raising `ReportSecurityError`.

Add `/evals/results/*.json` to `.gitignore`.

- [ ] **Step 4: Verify GREEN and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_report.py -q
git add app/evaluation/report.py tests/test_evaluation_report.py .gitignore
git commit -m "feat: publish reproducible evaluation reports"
```

---

### Task 7: CLI and Infrastructure Lifecycle

**Files:**
- Create: `app/scripts/run_evaluation.py`
- Test: extend `tests/test_evaluation_runner.py`

**Interfaces:**
- Consumes: `load_cases`, `AgentClient`, `run_evaluation`, `write_reports`, `dw_mysql_client_manager`, `DWMySQLRepository`, and `app_config.llm.model_name`.
- Produces: `build_parser() -> argparse.ArgumentParser`, `async_main(args) -> int`, and process entrypoint.

- [ ] **Step 1: Write failing CLI parser/progress tests**

Test parser defaults exactly:

```python
args = build_parser().parse_args([])
assert args.cases == Path("evals/cases.json")
assert args.endpoint == "http://127.0.0.1:8000/api/query"
assert args.timeout == 120.0
assert args.output_dir == Path("evals/results")
assert args.report == Path("evals/reports/latest.md")
```

Test `format_progress(completed, total, result)` contains the case ID, `completed/total`, latency, and `PASS`, `MISMATCH`, or the upper-case error type.

- [ ] **Step 2: Run and verify RED**

Run `UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_runner.py -q`.

Expected: import failure for CLI helpers.

- [ ] **Step 3: Implement CLI**

`async_main` performs this lifecycle:

```python
cases = load_cases(args.cases)
dw_mysql_client_manager.init()
try:
    async with dw_mysql_client_manager.session_factory() as session:
        repository = DWMySQLRepository(session)
        async with AgentClient(args.endpoint, args.timeout) as client:
            run = await run_evaluation(
                cases, repository, client, app_config.llm.model_name, args.endpoint, print_progress
            )
    json_path, report_path = write_reports(run, args.output_dir, args.report)
finally:
    await dw_mysql_client_manager.close()
```

Print summary and paths. Return `1` if any case has `error_type == "gold_sql_error"`; return `0` for Agent errors or mismatches because they are legitimate evaluation outcomes. Dataset loading, database initialization, and report-writing exceptions are caught by `main()`, printed to stderr, and exit with status `1`.

- [ ] **Step 4: Verify GREEN and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest tests/test_evaluation_runner.py -q
UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check app/evaluation app/scripts/run_evaluation.py tests
git add app/scripts/run_evaluation.py tests/test_evaluation_runner.py
git commit -m "feat: add text-to-sql evaluation CLI"
```

---

### Task 8: Full Offline Verification and Live 30-Case Baseline

**Files:**
- Create at runtime: `evals/reports/latest.md`
- Create and ignore at runtime: `evals/results/eval-<timestamp>.json`
- Modify: `README.md`

**Interfaces:**
- Consumes the finished CLI and an already-running backend plus Docker services.
- Produces the real baseline report and public usage documentation.

- [ ] **Step 1: Run complete offline verification**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest -q
UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .
corepack pnpm --dir frontend build
git diff --check
```

Expected: all tests pass, Ruff reports no errors, frontend build exits 0, and Git reports no whitespace errors.

- [ ] **Step 2: Confirm required services without mutating them**

```bash
docker compose -f docker/docker-compose.yaml ps
curl -sS http://127.0.0.1:9200
curl -sS http://127.0.0.1:6333/healthz
curl -i http://127.0.0.1:8081/health
curl -N --max-time 120 -sS -X POST http://127.0.0.1:8000/api/query -H 'Content-Type: application/json' -d '{"query":"统计华北地区的销售总额"}'
```

Expected: infrastructure health checks succeed and the smoke query yields a `result` SSE event.

- [ ] **Step 3: Run the real sequential baseline**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run python -m app.scripts.run_evaluation
```

Expected: progress reaches `30/30`, a timestamped JSON file is written, and `evals/reports/latest.md` is generated from the same run. Do not claim an accuracy before reading this output.

- [ ] **Step 4: Audit the generated report**

Verify:

```bash
rg -n "sk-[A-Za-z0-9_-]{8,}" evals/reports/latest.md evals/results || true
sed -n '1,280p' evals/reports/latest.md
```

Expected: secret scan returns no matches; the report contains 30 total cases and its failure counts reconcile with its per-case details.

- [ ] **Step 5: Update README**

Add a “Text-to-SQL 自动评测” section containing:

```markdown
## 🧪 Text-to-SQL 自动评测

本分支提供 30 条分级业务问题组成的端到端评测集。评测器串行调用真实 SSE 接口，并将 Agent 查询结果与标准 SQL 执行结果比较。

```bash
uv run python -m app.scripts.run_evaluation
```

报告覆盖执行成功率、结果准确率、分难度准确率、P50/P95 延迟、自动纠错率和失败原因。最新一次真实运行结果见 [评测报告](evals/reports/latest.md)。
```

Replace the README’s fixed “21 tests” wording with a non-stale phrase or the freshly verified current count.

- [ ] **Step 6: Re-run final verification and commit**

```bash
UV_CACHE_DIR="$PWD/.uv-cache" uv run pytest -q
UV_CACHE_DIR="$PWD/.uv-cache" uv run ruff check .
corepack pnpm --dir frontend build
git diff --check
git add README.md evals/reports/latest.md
git commit -m "docs: publish text-to-sql evaluation baseline"
```

Expected: all verification commands exit 0 and the final commit contains only documentation plus the generated Markdown baseline.

---

## Final Verification Checklist

- [ ] The real dataset has 30 unique cases and a 10/10/10 difficulty split.
- [ ] Every new pure function or behavior was introduced by a failing test.
- [ ] The full pytest suite passes with no warnings or failures.
- [ ] Ruff passes for the whole repository.
- [ ] Frontend TypeScript and Vite production build pass.
- [ ] One smoke query returns the expected SSE result after all changes.
- [ ] The sequential live run reaches 30/30 and produces both report formats.
- [ ] The Markdown report contains real, internally consistent metrics.
- [ ] Secret scanning finds no API keys in tracked files or evaluation artifacts.
- [ ] Git working tree is clean after commits.

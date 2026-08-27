# Text-to-SQL 端到端评测系统设计

## 1. 背景与目标

当前电商问数 Agent 已能完成元数据混合检索、LangGraph 多阶段编排、SQL 生成与修正、安全校验、数据库执行和 SSE 返回，但还缺少可重复、可量化的质量评估。

本功能将建立 30 条分级业务问题组成的固定评测集，通过真实 `/api/query` 接口运行完整 Agent 链路，并用标准 SQL 的执行结果作为事实基准。一次评测结束后，系统输出机器可读的 JSON 明细和适合 GitHub、简历及面试展示的 Markdown 报告。

目标：

- 量化 Agent 的端到端执行成功率和结果准确率。
- 分别观察简单、中等、困难问题的表现。
- 记录延迟、自动纠错使用情况和失败原因。
- 保证同一套用例能够在 Prompt、模型或检索策略变化后重复回归。
- 让评测方法、数据和结果可被面试官检查，而不是只展示人工挑选的成功案例。

## 2. 非目标

本阶段不实现以下能力：

- 不使用 LLM-as-a-Judge，避免额外费用和非确定性。
- 不以生成 SQL 文本是否与标准 SQL 完全相同作为主判据。
- 不并发调用 Agent，避免触发模型限流或加重本机 Docker 内存压力。
- 不评测多轮会话、权限系统、数据隔离或自然语言答案质量。
- 不把真实 API Key、完整 Prompt 或敏感运行环境信息写入报告。

## 3. 方案选择

采用“标准 SQL 执行结果等价”方案。

每条用例同时包含自然语言问题和人工校验过的标准 SQL。评测器将自然语言问题发送给真实 Agent 接口，再通过现有 DW MySQL 连接执行标准 SQL。两边结果经过相同的规范化处理后比较。

这一方案允许 Agent 生成与标准答案写法不同但语义等价的 SQL，同时避免 SQL 文本匹配产生大量误判，也不依赖另一个大模型担任裁判。

## 4. 评测集设计

### 4.1 规模和分级

评测集固定包含 30 条用例：

| 难度 | 数量 | 主要能力 |
| --- | ---: | --- |
| `easy` | 10 | 单表统计、单条件筛选、基础聚合、简单去重 |
| `medium` | 10 | 两表关联、时间筛选、分组统计、排序和 Top N |
| `hard` | 10 | 三表及以上关联、多条件组合、多维聚合、分组后排序、业务指标组合 |

问题覆盖以下业务维度，并保证每种至少出现两次：

- 销售额 `SUM(order_amount)`
- 销量 `SUM(order_quantity)`
- 订单数 `COUNT(*)` 或 `COUNT(order_id)`
- 地区和省份
- 商品、品类和品牌
- 客户性别和会员等级
- 年、季度、月份和日期范围
- 排序与 Top N

### 4.2 难度判定

- `easy`：最多访问一张表，或只做一个无歧义的基础聚合。
- `medium`：需要两张表关联，或同时包含分组、筛选、排序中的两项。
- `hard`：需要三张及以上表关联，或同时包含多维筛选、聚合、排序、Top N 等至少三项操作。

### 4.3 用例数据结构

评测集保存在 `evals/cases.json`。每条记录结构如下：

```json
{
  "id": "easy-01",
  "difficulty": "easy",
  "category": "aggregation",
  "question": "统计所有订单的销售总额",
  "gold_sql": "SELECT SUM(order_amount) AS 销售总额 FROM fact_order",
  "order_sensitive": false
}
```

字段约束：

- `id`：全局唯一，格式为 `<difficulty>-<两位序号>`。
- `difficulty`：只能是 `easy`、`medium` 或 `hard`。
- `category`：使用稳定的英文分类名，例如 `aggregation`、`join`、`ranking`、`time_filter`、`multi_dimension`。
- `question`：发送给 Agent 的完整中文问题。
- `gold_sql`：仅允许单条只读查询，由评测器通过 SQL 安全护栏校验后执行。
- `order_sensitive`：Top N 或明确要求排序的问题为 `true`，其余为 `false`。

加载评测集时必须验证：总数恰好为 30、三个难度各 10 条、ID 不重复、字段完整、标准 SQL 能通过只读安全校验。

## 5. 系统结构

新增 `app/evaluation` 包，各模块职责如下：

- `models.py`：定义用例、单条评测结果和汇总报告的数据模型。
- `dataset.py`：加载并验证 `evals/cases.json`。
- `sse.py`：调用 `/api/query` 并解析 `progress`、`result`、`error` 三类 SSE 事件。
- `comparison.py`：规范化并比较 Agent 结果与标准 SQL 结果。
- `metrics.py`：计算整体指标、难度分层指标、延迟分位数和失败分布。
- `report.py`：写出 JSON 原始结果和 Markdown 摘要。
- `runner.py`：串行调度 30 条用例，记录每条耗时和事件，协调数据库基准查询与报告生成。
- `app/scripts/run_evaluation.py`：命令行入口。

测试文件分别覆盖数据集校验、SSE 解析、结果比较、指标汇总和报告生成。测试通过伪造的 SSE 文本和固定结果运行，不访问 DeepSeek 或 Docker 服务。

## 6. 执行流程

每条用例按以下顺序执行：

1. 读取并校验用例结构。
2. 使用现有 `SQLGuard` 校验标准 SQL，标准 SQL 可访问全部教学数仓表，最大返回 200 行。
3. 通过现有 DW MySQL Repository 执行标准 SQL，得到基准结果。
4. 记录开始时间，将自然语言问题 POST 到 `http://127.0.0.1:8000/api/query`。
5. 持续解析 SSE，收集执行步骤、最终结果或错误。
6. 记录端到端耗时；若出现“校正SQL”步骤，则标记本用例使用了自动纠错。
7. 将 Agent 结果与基准结果规范化后比较。
8. 保存单条结果，继续下一条；单条失败不得中断剩余用例。
9. 全部完成后汇总指标并生成报告。

默认每条用例超时 120 秒。HTTP 连接失败、SSE 格式错误、Agent 错误事件、无结果结束、标准 SQL 执行失败和超时都必须被分类记录。

## 7. 结果比较规则

比较分为“执行结果等价”和“字段结构一致”两个维度。

### 7.1 值规范化

- `None` 保持为空值。
- 整数保持整数。
- 浮点数和 Decimal 统一量化到小数点后两位，允许教学数仓中 `FLOAT` 带来的微小误差。
- 日期和时间转换成 ISO 字符串。
- 其他值转换成稳定字符串。

### 7.2 行比较

- 主指标 `execution_match` 比较每行的值序列，不因中文别名不同而把正确结果判错。
- 辅助指标 `schema_match` 比较字段名序列，用来发现结果值正确但字段表达不一致的情况。
- `order_sensitive=false` 时，对规范化后的行进行稳定排序再比较。
- `order_sensitive=true` 时，严格保持返回顺序比较。
- 行数、列数或任意规范化值不同，`execution_match` 均为失败。

## 8. 指标定义

报告至少包含以下指标：

- `total_cases`：固定为 30。
- `completed_cases`：收到 `result` 事件的用例数。
- `execution_success_rate`：`completed_cases / total_cases`。
- `execution_accuracy`：`execution_match=true` 的用例数除以 30。
- `schema_match_rate`：`schema_match=true` 的用例数除以 30。
- `accuracy_by_difficulty`：三个难度分别计算执行准确率。
- `accuracy_by_category`：按业务类别计算执行准确率。
- `average_latency_ms`：全部已发起用例的平均端到端耗时。
- `p50_latency_ms` 和 `p95_latency_ms`：使用线性插值分位数。
- `correction_rate`：出现至少一次“校正SQL”步骤的用例数除以 30。
- `failure_reasons`：按错误分类统计次数。

报告不得预设或伪造准确率目标。首次完整运行产生的数据作为基线，后续优化与该基线比较。

## 9. 输出文件

每次运行生成：

- `evals/results/eval-<UTC时间戳>.json`：包含运行元数据、汇总指标和 30 条明细。
- `evals/reports/latest.md`：覆盖写入最近一次可读报告，包含汇总表、分层准确率、失败用例和运行环境说明。

时间戳 JSON 默认加入 `.gitignore`，避免仓库积累大量运行产物。`latest.md` 和固定评测集进入 Git，用于展示当前基线。报告中只记录模型名称和接口类型，不记录 API Key。

## 10. 命令行接口

默认命令：

```bash
uv run python -m app.scripts.run_evaluation
```

支持以下参数：

- `--cases evals/cases.json`
- `--endpoint http://127.0.0.1:8000/api/query`
- `--timeout 120`
- `--output-dir evals/results`
- `--report evals/reports/latest.md`

命令启动时打印用例总数；每完成一条打印 ID、状态、耗时和累计准确率；结束后打印汇总指标及两个输出路径。只要评测基础设施能够完整处理全部用例，命令正常退出；Agent 答错属于评测结果，不导致非零退出。数据集非法、数据库不可用或报告无法写入属于基础设施错误，命令非零退出。

## 11. 测试策略

实现严格遵循测试驱动开发：先写失败测试，再写最小实现。

自动化测试至少覆盖：

- 正确加载 30 条、难度均衡的数据集。
- 拒绝重复 ID、错误数量、错误难度和非只读标准 SQL。
- SSE 分块跨行、多个事件、错误事件和流结束无结果。
- 浮点规范化、无序比较、顺序敏感比较、字段名差异和行列不一致。
- 成功率、准确率、分难度指标、P50/P95、纠错率和失败分布。
- JSON 与 Markdown 报告包含必要字段且不泄露密钥。

`pytest` 不运行真实 30 条 Agent 调用。完整评测通过命令行显式触发，防止日常测试产生 API 费用。

## 12. 验收标准

功能完成必须同时满足：

1. `evals/cases.json` 恰好包含 30 条有效用例，三个难度各 10 条。
2. 单元测试全部通过，Ruff 检查通过。
3. 前端生产构建仍通过。
4. 真实 30 条评测能够从第一条运行到最后一条，单条失败不会中断。
5. 生成 JSON 明细和 Markdown 报告，指标计算可由明细复核。
6. `latest.md` 中的准确率来自真实运行，不手工修改。
7. README 补充评测命令、指标定义和最新报告链接。
8. 不提交 `.env`、API Key 或包含密钥的日志。


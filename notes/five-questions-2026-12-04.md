# rsi-agent 五问（2026-12-04）

> 触发：本轮给 rsi-agent 接了 F9 提交就绪闸（`rsi_agent/submission_gate.py` + runner 接线，提交 9c2792a）。
> 题面全文见 `.agent-memory/prompts/five-questions.md`（本文件只记结论与证据，不复述题面）。

## 0. 基线（先测量）

- 规模：`wc -l rsi_agent/*.py` → **1,140 行**（`rsi_agent/submission_gate.py` 89 行是新增）。
- 测试：`python3 -m unittest discover -s tests` → **OK，suite=3.66 s**（49 tests）。
- 端到端演示：`python3 scripts/submission_gate_demo.py` → DEMO_OK，三次计时 **0.41 / 0.54 / 0.49 s**。

## 1. 性能 ×100

- 裁决：**不采纳（无目标可提）**。判据：本轮改动的热路径只有每代一次 O(1) 的 `check_submission` 调用（`rsi_agent/runner.py` 主循环内，调用前 `pub.passed` 短路），整仓没有任何吞吐/延迟敏感代码（`grep -rn "time.sleep\|while True" rsi_agent/` 无命中）。
- 真实数字：套件 3.66 s、演示 ~0.47 s（中位）。瓶颈在 41 个负控测试的 sealed 评分桩，不在新闸。
- 结论写成「实测 0 倍目标、无瓶颈可优化」，不把 100 当结果。

## 2. 删一半代码

- 裁决：**不采纳（本轮不删）**，理由：删半 = 行为变更，与本轮「新增一模块 + 接线」不可追溯（AGENTS.md 32 条）。
- 已做的判据：1,140 行里 41 个测试 + 5 个适配器（`ale_adapter`/`swe_adapter`/`tasks`/`isolated_sealed`/`nc_guard`）各有测试引用，未发现可证死代码。
- 进待办：需先 `python3 -m vulture rsi_agent/` 出候选清单再逐条验证（未跑）。

## 3. 边界与逻辑漏洞

逐类扫，每条给复现：

| 输入域 | 查了什么 | 结论 |
|---|---|---|
| `launched=0` | `V(0,0,0,0.1)` | `NO_VALIDATION_LAUNCHED`（除零被挡） |
| `completed>launched` | `V(5,9,1,0.1)` | `INVALID_EVIDENCE` |
| `budget=nan/1.5` | `V(10,5,1,float('nan'))` / `V(10,5,1,1.5)` | 均 `INVALID_EVIDENCE`（NaN 比较为假故走区间校验） |
| 覆盖率边界 | `V(10,5,0,0.1)`（恰 0.5）、`V(1000,499,1,0.1)` | 前者 `NO_FULL_SEEDED_RUN`、后者 `LOW_COVERAGE`（严格小于，不漏边界） |
| `min_coverage>1` | `min_coverage=1.01` | `LOW_COVERAGE`，不会误放行 |
| 并发 | 单线程 runner，闸无共享状态 | 已查，无命中 |
| 失败注入 | 拦截时 `sealed.evaluate` 调用数 = 0 | 测试 R7 断言 `sealed_evaluations == 0` |

- 真漏洞（已修/已覆盖）：无残留；本轮修过的两个是「生成器表达式放错位置」与「`_realpha` 多传参数」，均被测试抓住。
- 不修项：`submission_gate` 只在 `pub.passed` 后才跑，因此「公开闸已挂但验证不足」不会单独记账——设计使然（没通过公开闸本来就不该提交），写在此处备查。

## 4. 无限时间重做方案

- 若今天重做：闸应拿**证据对象本身**（含历史代际与 sealed 前的完整上下文），而不是零参回调 `Callable[[], SubmissionDecision]`。
- **当前方案最贵的决定**：把闸做成零参回调 —— 便宜但让「趋势类判据」（例如连续两代验证质量下降）无法表达。
- 迁移成本：`runner.py` 一处签名 + 2 个测试改调用，约 30 行内，回滚点 = `git revert 9c2792a`。
- 与 1/2 交叉：改成带上下文回调不改变性能结论，也不妨碍后续删减。

## 5. 顶级工程师打磨

| 项 | 现状证据 | 改法 | 验证 |
|---|---|---|---|
| 魔法数 | `rsi_agent/submission_gate.py:56` `min_coverage: float = 0.5` | 提为模块常量 `DEFAULT_MIN_COVERAGE` 并在 docstring 写来源（RSI Bench 5/10） | 新增断言 `DEFAULT_MIN_COVERAGE == 0.5` |
| 类型 | 回调类型仅写在 runner 注释里 | `SubmissionGate = Callable[[], SubmissionDecision]` 显式化 | `python3 -m py_compile` + 单测 |
| 文档 | 模块 docstring 有判据来源，但没写「默认关闭」 | 补一行说明 opt-in 与默认行为不变 | 无（文本项） |

- 砍掉未验证项：不写"更优雅"的重构建议。

## 待办 / 未做

1. `vulture` 死代码候选扫描（第 2 条所需的前置证据，未跑）。
2. 闸回调签名带上下文（第 4 条）——迁移成本已估，未做。
3. `DEFAULT_MIN_COVERAGE` 常量与类型别名（第 5 条）——一句话改动，未做。
4. 第 1 条「100 倍」：无目标，标记不适用。

**最值得先做的一件事**：把闸回调签名改成带上下文（第 4 条）——它决定这套闸能不能表达趋势类判据，成本 30 行。

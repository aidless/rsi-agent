r"""F9 提交就绪闸（验证覆盖率）——反证 / 正例 / 假阳守卫。

来源：Scale Labs RSI Bench 9 条轨迹（2026-12-04 落盘），验证「次数」与分数无关，
「完成率」才有信号。每个用例都对着那条证据里的一个真实形态：

- R1 低覆盖必红：30 启动 / 7 完成 = 0.23 → LOW_COVERAGE（GPT-6.2 low 那条 −8.58）
- R2 零验证必红：0 启动就提交 → NO_VALIDATION_LAUNCHED（Grok 那条）
- R3 无完整多种子必红：20/20 但 full_seeded=0 → NO_FULL_SEEDED_RUN（单种子分不清种子噪声）
- R4 非法证据 fail-closed：completed>launched / 负数 / budget>1 一律 INVALID_EVIDENCE
- R5 边界：coverage 恰等阈值算过（5/10 且 full_seeded=1 → OK，即全场最高那条）
- R6 假阳守卫：高覆盖 + 有完整多种子 → 必须放行，闸不能变成恒红
- R7 接线：gate 拒绝时 runner 不得触碰密封集（sealed_evaluations==0）、
      generations 里留 blocked=code、审计链仍完整可验
- R8 接线：默认不传 gate 时结果与既有默认逐位一致（opt-in，不改既有结论）
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rsi_agent.runner import RSIRunner
from rsi_agent.submission_gate import (
    SubmissionDecision,
    ValidationEvidence,
    check_submission,
)


class TestCheckSubmission(unittest.TestCase):
    def test_r1_low_coverage_blocks(self):
        d = check_submission(ValidationEvidence(30, 7, 0))
        self.assertFalse(d.passed)
        self.assertEqual(d.code, "LOW_COVERAGE")

    def test_r2_zero_validation_blocks(self):
        d = check_submission(ValidationEvidence(0, 0, 0))
        self.assertFalse(d.passed)
        self.assertEqual(d.code, "NO_VALIDATION_LAUNCHED")

    def test_r3_no_full_seeded_blocks(self):
        d = check_submission(ValidationEvidence(20, 20, 0))
        self.assertFalse(d.passed)
        self.assertEqual(d.code, "NO_FULL_SEEDED_RUN")
        # 关掉这条要求就该放行 —— 证明红是这一条造成的，不是别的
        self.assertTrue(check_submission(ValidationEvidence(20, 20, 0),
                                         require_full_seeded=False).passed)

    def test_r4_invalid_evidence_fails_closed(self):
        cases = [
            ValidationEvidence(5, 6, 1),      # 完成数大于启动数
            ValidationEvidence(-1, 0, 0),     # 负计数
            ValidationEvidence(5, 5, 1, 1.5), # 预算越界
        ]
        for ev in cases:
            d = check_submission(ev)
            self.assertFalse(d.passed, ev)
            self.assertEqual(d.code, "INVALID_EVIDENCE", ev)

    def test_r5_boundary_exactly_at_threshold_passes(self):
        # 5/10 = 0.5 恰在阈值上：按 >= 放行（这条正是 RSI Bench 全场最高 97.62）
        d = check_submission(ValidationEvidence(10, 5, 1))
        self.assertTrue(d.passed, d.reason)
        self.assertEqual(d.code, "OK")

    def test_r6_false_positive_guard_high_coverage_not_blocked(self):
        # 假阳守卫：完备证据必须放行，否则闸是恒红装饰
        self.assertTrue(check_submission(ValidationEvidence(22, 22, 3)).passed)
        self.assertTrue(check_submission(ValidationEvidence(1, 1, 1)).passed)


class TestRunnerWiring(unittest.TestCase):
    def test_r7_blocked_gate_never_touches_sealed(self):
        blocked = lambda: SubmissionDecision(False, "LOW_COVERAGE", "7/30 完成")
        runner = RSIRunner(generations=12, submission_gate=blocked)
        r = runner.run()
        self.assertEqual(r.sealed_evaluations, 0, "被拒的代不得触碰密封集")
        self.assertFalse(any(g.promoted for g in r.generations))
        blocked_gens = [g for g in r.generations if g.blocked]
        self.assertTrue(blocked_gens, "被拒的代必须留下 blocked 标记")
        for g in blocked_gens:
            self.assertEqual(g.blocked, "LOW_COVERAGE")
            self.assertTrue(g.public.passed, "拦截必须来自 F9 而非公开闸本身")
            self.assertIsNone(g.private, "被拒的代不得有密封结果")
        self.assertTrue(r.audit_ok, r.audit_detail)
        kinds = [rec.kind for rec in runner.audit.records]
        self.assertIn("submission_gate", kinds, "被拒必须留审计事件")
        rejected = [rec for rec in runner.audit.records
                    if rec.kind == "submission_gate" and rec.payload.get("passed") is False]
        self.assertTrue(rejected, "拒因必须进审计 payload")
        self.assertEqual(rejected[0].payload["code"], "LOW_COVERAGE")

    def test_r8_opt_in_does_not_change_default(self):
        base = RSIRunner(generations=12).run().as_dict()
        again = RSIRunner(generations=12).run().as_dict()
        self.assertEqual(base, again, "同种子必须逐位一致")
        # 默认不启用闸：任何代都不应有 blocked 标记
        self.assertFalse(any(g["blocked"] for g in base["generations"]))


if __name__ == "__main__":
    unittest.main()

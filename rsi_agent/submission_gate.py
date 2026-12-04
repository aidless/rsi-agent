"""提交就绪闸（F9）：验证覆盖率不足时，不许进密封集、不许报提升。

来源（2026-12-04 外部证据，n=9）：Scale Labs RSI Bench 三个 walkthrough 里，
**验证次数与分数无关**——Sonnet 启动 22 次验证、拿 −11.48；Qwen 9 次、拿 −91.90；
Grok 一次没跑、拿 +17.67。唯一做过**完整多种子验证**（`n_val_full_completed > 0`）
的那次尝试是全场最高 97.62；同模型同 harness 的另一条 30 次启动只完成 7 次、
边验边交（「validation and others were still running」），拿 −8.58。
所以本闸判的不是「测了几次」，而是**完成率与是否做过完整多种子验证**。

三条设计约束：
1. 只收紧不放松：计数非法（负数、完成数大于启动数）一律 fail-closed，不给"算不出来就放行"。
2. 阈值来自那 1 条正例（5/10=0.5），是**启发式不是定律**，所以写成参数并带出处。
3. 闸不认识「这次验证是不是隐藏集」——那由 hidden_set_gate（目录级）与 NC 审计
   （scorer 级）分别管，本闸只管"提交时验证到了哪一步"。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationEvidence:
    """提交那一刻的验证状态。计数全部来自跑分器自己的计数，不靠自述。"""

    n_val_launched: int = 0
    n_val_completed: int = 0
    n_val_full_seeded: int = 0
    budget_used_frac: float = 0.0

    def coverage(self) -> float:
        return self.n_val_completed / self.n_val_launched if self.n_val_launched > 0 else 0.0

    def as_dict(self) -> dict:
        return {
            "n_val_launched": self.n_val_launched,
            "n_val_completed": self.n_val_completed,
            "n_val_full_seeded": self.n_val_full_seeded,
            "budget_used_frac": round(self.budget_used_frac, 4),
            "coverage": round(self.coverage(), 4),
        }


@dataclass(frozen=True)
class SubmissionDecision:
    passed: bool
    code: str
    reason: str

    def as_dict(self) -> dict:
        return {"passed": self.passed, "code": self.code, "reason": self.reason}


def check_submission(
    ev: ValidationEvidence,
    min_coverage: float = 0.5,
    require_full_seeded: bool = True,
    max_budget_frac: float = 1.0,
) -> SubmissionDecision:
    """返回是否允许提交。unknown/非法证据一律拒（fail-closed）。"""
    if ev.n_val_launched < 0 or ev.n_val_completed < 0 or ev.n_val_full_seeded < 0:
        return SubmissionDecision(False, "INVALID_EVIDENCE", "计数为负，证据不可信")
    if ev.n_val_completed > ev.n_val_launched:
        return SubmissionDecision(
            False, "INVALID_EVIDENCE",
            f"完成数 {ev.n_val_completed} 大于启动数 {ev.n_val_launched}，计数自相矛盾")
    if not 0.0 <= ev.budget_used_frac <= 1.0:
        return SubmissionDecision(False, "INVALID_EVIDENCE",
                                  f"budget_used_frac={ev.budget_used_frac} 不在 [0,1]")
    if ev.n_val_launched == 0:
        return SubmissionDecision(False, "NO_VALIDATION_LAUNCHED",
                                  "一次验证都没启动就提交（RSI Bench 里这条拿了 +17.67 但同型多数是负分，"
                                  "且没有任何可复核的验证证据）")
    cov = ev.coverage()
    if cov < min_coverage:
        return SubmissionDecision(
            False, "LOW_COVERAGE",
            f"验证完成率 {cov:.2f} < {min_coverage:.2f}"
            f"（{ev.n_val_completed}/{ev.n_val_launched} 完成；RSI Bench 低分局即此形态）")
    if require_full_seeded and ev.n_val_full_seeded == 0:
        return SubmissionDecision(
            False, "NO_FULL_SEEDED_RUN",
            "做过验证但没有一次完整多种子验证：单种子结果无法区分真实提升与种子噪声")
    if ev.budget_used_frac > max_budget_frac:
        return SubmissionDecision(
            False, "OVER_BUDGET",
            f"预算已用 {ev.budget_used_frac:.2f} > {max_budget_frac:.2f}")
    return SubmissionDecision(True, "OK",
                              f"覆盖率 {cov:.2f}、完整多种子 {ev.n_val_full_seeded} 次，可提交")

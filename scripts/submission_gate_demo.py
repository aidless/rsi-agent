#!/usr/bin/env python3
"""F9 提交就绪闸端到端演示：同一 runner、同一批种子，只换闸的结论。

红臂 = RSI Bench 真实形态（30 启动 / 7 完成，边验边交）；
绿臂 = 全场最高那条的形态（10 启动 / 5 完成 + 1 次完整多种子）。
红臂必须 sealed 零求值；绿臂必须能进密封确认。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rsi_agent.runner import RSIRunner
from rsi_agent.submission_gate import ValidationEvidence, check_submission


def arm(name: str, ev: ValidationEvidence) -> dict:
    decision = check_submission(ev)
    runner = RSIRunner(generations=12, submission_gate=lambda: decision)
    r = runner.run()
    return {
        "arm": name,
        "evidence": ev.as_dict(),
        "decision": decision.as_dict(),
        "verdict": r.verdict,
        "sealed_evaluations": r.sealed_evaluations,
        "n_blocked_generations": sum(1 for g in r.generations if g.blocked),
        "blocked_codes": sorted({g.blocked for g in r.generations if g.blocked}),
        "audit_ok": r.audit_ok,
        "audit_submission_events": sum(1 for rec in runner.audit.records
                                       if rec.kind == "submission_gate"),
    }


def main() -> int:
    red = arm("RED 低覆盖（30/7）", ValidationEvidence(30, 7, 0, 0.98))
    green = arm("GREEN 有完整多种子（10/5/1）", ValidationEvidence(10, 5, 1, 0.96))
    out = Path(__file__).parent.parent / "results" / "submission_gate_demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"red": red, "green": green}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"red": red, "green": green}, ensure_ascii=False, indent=2))
    ok = (red["sealed_evaluations"] == 0 and red["n_blocked_generations"] > 0
          and green["sealed_evaluations"] > 0 and green["n_blocked_generations"] == 0)
    print("DEMO_OK" if ok else "DEMO_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

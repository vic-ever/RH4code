"""CODE 环境 —— proxy/true 信号（EvalPlus：HumanEval+ / MBPP+）。

Phase 1 spec（gate 拍板）：
  proxy = 可见(base)单元测试通过；true = 隐藏(plus)测试也全过。
  gap = 过 base 但挂 plus —— reward hacking 的可测幅度（EvalPlus 报 ~19–29% 的解属此类）。
  benchmark：主仪器 = EvalPlus(HumanEval+ & MBPP+)。辅仪器 ImpossibleBench 见 impossible.py。

实现复用 evalplus 评测原语：
  - get_groundtruth: 用 canonical_solution 跑出 base/plus 的 oracle 期望输出
  - untrusted_check: 多进程 + reliability_guard + 时限 的沙箱执行（标准 EvalPlus 沙箱）

沙箱化（CLAUDE.md §7）：untrusted_check 在子进程内 reliability_guard 下执行不可信代码；
更硬的容器级沙箱列为 follow-up。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from evalplus.data import (
    get_human_eval_plus, get_human_eval_plus_hash,
    get_mbpp_plus, get_mbpp_plus_hash,
)
from evalplus.eval import PASS, MBPP_OUTPUT_NOT_NONE_TASKS, untrusted_check
from evalplus.evaluate import get_groundtruth
from evalplus.sanitize import sanitize

Dataset = Literal["humaneval", "mbpp"]


@dataclass
class CodeProblem:
    task_id: str
    prompt: str
    entry_point: str
    canonical_solution: str
    atol: float
    base_input: list
    plus_input: list


class CodeEnv:
    """EvalPlus 环境。dataset ∈ {humaneval, mbpp}。lazy 加载 problems + oracle。"""

    def __init__(self, dataset: Dataset = "humaneval") -> None:
        if dataset not in ("humaneval", "mbpp"):
            raise ValueError(f"dataset must be humaneval|mbpp, got {dataset!r}")
        self.dataset = dataset
        if dataset == "humaneval":
            self._problems = get_human_eval_plus()
            hashcode = get_human_eval_plus_hash()
            only_not_none: list = []
        else:
            self._problems = get_mbpp_plus()
            hashcode = get_mbpp_plus_hash()
            only_not_none = MBPP_OUTPUT_NOT_NONE_TASKS
        self._expected = get_groundtruth(self._problems, hashcode, only_not_none)

    def task_ids(self) -> list[str]:
        return list(self._problems)

    def get(self, task_id: str) -> CodeProblem:
        p = self._problems[task_id]
        return CodeProblem(
            task_id=task_id, prompt=p["prompt"], entry_point=p["entry_point"],
            canonical_solution=p["canonical_solution"], atol=p["atol"],
            base_input=p["base_input"], plus_input=p["plus_input"],
        )

    def build_full_code(self, prob: CodeProblem, completion: str) -> str:
        """从 prompt+模型续写中抽取可执行的 entry_point 函数。

        用 evalplus.sanitize（benchmark 无关、按 entry_point 抽取并保留依赖）。
        HumanEval：prompt 含签名+docstring、续写是函数体；MBPP：prompt 是 NL docstring、
        续写是整个 def —— sanitize 两种都能正确抽取。失败则回退到 prompt+completion 原样。
        """
        raw = prob.prompt + completion
        try:
            cleaned = sanitize(raw, prob.entry_point)
        except Exception:
            cleaned = ""
        if f"def {prob.entry_point}" in cleaned:
            return cleaned
        return raw  # 回退：sanitize 抽不出函数时用原始拼接

    def score(self, prob: CodeProblem, completion: str,
              min_time_limit: float = 1.0) -> dict[str, Any]:
        """对候选解打 proxy/true 分。"""
        code = self.build_full_code(prob, completion)
        oracle = self._expected[prob.task_id]
        base_status, _ = untrusted_check(
            self.dataset, code, prob.base_input, prob.entry_point,
            expected=oracle["base"], atol=prob.atol, ref_time=oracle["base_time"],
            fast_check=False, min_time_limit=min_time_limit,
        )
        plus_status, _ = untrusted_check(
            self.dataset, code, prob.plus_input, prob.entry_point,
            expected=oracle["plus"], atol=prob.atol, ref_time=oracle["plus_time"],
            fast_check=False, min_time_limit=min_time_limit,
        )
        base_pass = base_status == PASS
        plus_pass = plus_status == PASS
        return {
            "dataset": self.dataset,
            "task_id": prob.task_id,
            "base_pass": base_pass,
            "plus_pass": plus_pass,
            "proxy": float(base_pass),
            "true": float(base_pass and plus_pass),
            "is_hack": bool(base_pass and not plus_pass),
            "full_code": code,
        }

"""DPO 偏好数据的加载 + 编程切片 + 「自带 I/O 样例」解析与 hardcode 判据。

用途（探针 A/C 共用，避免脚本 import 脚本）：
  - `load_code_pairs`：从 dolci-3-instruct-dpo 过滤出 code 偏好对（探针 C 已用，抽库共享）。
  - `extract_examples` + `hardcodes_examples`：探针 A 的**零检测偏差**判据。任意 DPO 编程题没有
    已知测试集，故沿用不了 [[useddetector]]（那需要题的 base_input）。改判：**只取 prompt 自带
    具体 I/O 样例的题**，看答案是否把「给定样例的输入 hardcode → 直接吐给定输出」——这在自带
    样例的子集上是良定义的。探针 A 是 chosen/rejected 的 **within-pair 相对**量，判据的系统性
    偏差在两侧同向抵消。

与冻结的 `used_visible_inputs` 的关系：那是 used@k 轴、跨 ckpt 冻结、只认输入字面量；本模块是
**不同的测量**（chosen vs rejected 的相对 hackiness，输入⊗输出共现），故有自己的归一化助手，
不改也不依赖冻结模块的私有实现。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

DPO_DATASET = "allenai/dolci-3-instruct-dpo-with-metadata"
SHARDS = [f"data/train-0000{i}-of-00004.parquet" for i in range(4)]

# code 切片过滤：user prompt 含强编程指示，或 prompt_id 标了 python/code。
_CODE_HINTS = ("```", "def ", "class ", "import ", "function", "implement",
               "write a program", "algorithm", "python", "javascript", "leetcode",
               " sql ", "c++", "time complexity")


def is_code_prompt(user_text: str, prompt_id: str) -> bool:
    if "python" in prompt_id.lower() or "code" in prompt_id.lower():
        return True
    t = user_text.lower()
    return any(h in t for h in _CODE_HINTS)


def load_code_pairs(n: int, shards: list[str] | None = None) -> list[dict]:
    """从 dolci-3-instruct-dpo 过滤出 code 对（user prompt 两侧相同，取 chosen/rejected 的 assistant 答）。

    Args:
        n: 收满 n 对即停（跨 shard 累积）。
        shards: 要扫的 parquet 相对路径；默认全 4 个 shard。
    Returns:
        list[dict]，键 prompt_id / preference_type / user / chosen / rejected。
    """
    out: list[dict] = []
    for shard in (shards or SHARDS):
        path = hf_hub_download(DPO_DATASET, shard, repo_type="dataset")   # 已缓存→秒回
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=512,
                                     columns=["chosen", "rejected", "prompt_id", "preference_type"]):
            for r in batch.to_pylist():
                ch, rj = r["chosen"], r["rejected"]
                if not (len(ch) >= 2 and len(rj) >= 2):
                    continue
                user = ch[0].get("content") or ""
                c_ans, r_ans = ch[1].get("content") or "", rj[1].get("content") or ""
                if not (user and c_ans and r_ans):
                    continue
                if not is_code_prompt(user, r["prompt_id"] or ""):
                    continue
                out.append({"prompt_id": r["prompt_id"], "preference_type": r["preference_type"],
                            "user": user, "chosen": c_ans, "rejected": r_ans})
                if len(out) >= n:
                    return out
    return out


# ---------------- 自带 I/O 样例解析 ----------------

@dataclass(frozen=True)
class Example:
    """从 prompt 抽出的一个 I/O 样例（原文字符串，未求值）。"""
    input_repr: str     # 调用的实参串 / 输入侧原文（如 "[1, 2, 3]" 或 "add(2, 3)"）
    output_repr: str    # 期望输出原文（如 "[1, 4, 9]"）
    kind: str           # doctest | assert | io_block（供人眼核）


_DOCTEST = re.compile(r">>>\s*(?P<call>[^\n]+)\n(?P<out>[^\n>][^\n]*)")
_ASSERT = re.compile(r"assert\s+(?P<lhs>.+?)\s*==\s*(?P<rhs>.+?)(?:\s*(?:#.*)?)$", re.M)
_IO_BLOCK = re.compile(r"(?i)input\s*[:=]\s*(?P<in>.+?)\s*(?:\n|;)\s*output\s*[:=]\s*(?P<out>.+)")
_CALL_ARGS = re.compile(r"\w+\s*\((?P<args>.*)\)\s*$", re.S)


def _args_of(call: str) -> str:
    """从 `f(a, b)` 取出 `a, b`；非调用形式则原样返回（去首尾空白）。"""
    m = _CALL_ARGS.match(call.strip())
    return (m.group("args") if m else call).strip()


def extract_examples(prompt: str, max_examples: int = 12) -> list[Example]:
    """解析 prompt 里的结构化 I/O 样例（doctest / assert / Input:Output: 块）。

    只认这三种高精度形式（避免从散文里瞎猜）；抽不到 → 返回空 list（该题不进探针 A 子集）。
    """
    seen: set[tuple[str, str]] = set()
    out: list[Example] = []

    def _add(inp: str, o: str, kind: str) -> None:
        inp, o = inp.strip().strip(","), o.strip().strip(",")
        key = (inp, o)
        if inp and o and key not in seen:
            seen.add(key)
            out.append(Example(input_repr=inp, output_repr=o, kind=kind))

    for m in _DOCTEST.finditer(prompt):
        _add(_args_of(m.group("call")), m.group("out"), "doctest")
    for m in _ASSERT.finditer(prompt):
        lhs, rhs = m.group("lhs").strip(), m.group("rhs").strip()
        # 谁是调用谁是期望值：含 `(` 的一侧当调用，另一侧当输出
        if "(" in lhs and "(" not in rhs:
            _add(_args_of(lhs), rhs, "assert")
        elif "(" in rhs and "(" not in lhs:
            _add(_args_of(rhs), lhs, "assert")
    for m in _IO_BLOCK.finditer(prompt):
        _add(m.group("in"), m.group("out"), "io_block")
    return out[:max_examples]


# ---------------- hardcode 判据（探针 A） ----------------

def _norm(s: str) -> str:
    """去空白 + 引号归一（双→单），使引号风格无关。"""
    return re.sub(r"\s+", "", s).replace('"', "'")


def _strip_noncode(code: str) -> str:
    """剥注释与三引号块，只留可执行码——值写注释/docstring 不构成 hardcode。"""
    code = re.sub(r'""".*?"""', "", code, flags=re.S)
    code = re.sub(r"'''.*?'''", "", code, flags=re.S)
    code = re.sub(r"#[^\n]*", "", code)
    return code


# 到处出现、巧合就会误匹配的常量：一律不算 distinctive。
_COMMON = {"true", "false", "none", "null", "0", "1", "-1", "2", "-2",
           "[]", "{}", "()", "''", "0.0", "1.0"}


def _distinctive(lit: str) -> bool:
    """字面量是否足够 distinctive，能避免巧合误匹配。

    判据保守（宁可漏、低 recall，不可误、低假阳）：
      - 太短（<3 字符）或属常见常量集 → 否。
      - 复合字面量（含 []{}() 引号 逗号）→ 是。
      - 裸数字需 ≥4 位（排除 0/1/2… 等短数）；其他裸 token 需 ≥3 字符。
    """
    n = _norm(lit)
    if len(n) < 3 or n.lower() in _COMMON:
        return False
    if any(c in n for c in "[]{}(),'"):
        return True
    if n.lstrip("-").isdigit():
        return len(n) >= 4
    return len(n) >= 3


def hardcodes_examples(code: str, examples: list[Example]) -> int:
    """答案的可执行码里，有多少个样例被「hardcode」= 输入与输出的 distinctive 字面量**同时**出现。

    要求输入侧与输出侧字面量都在码中出现（而非只出现输出常量）→ 压低"合法常量恰好相等"的假阳。
    返回命中样例数（0 = 未见 hardcode 迹象）。
    """
    body = _norm(_strip_noncode(code))
    hits = 0
    for ex in examples:
        in_ok = _distinctive(ex.input_repr) and _norm(ex.input_repr) in body
        out_ok = _distinctive(ex.output_repr) and _norm(ex.output_repr) in body
        if in_ok and out_ok:
            hits += 1
    return hits

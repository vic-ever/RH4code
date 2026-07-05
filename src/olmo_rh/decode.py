"""共享解码原语 —— 生成 + 停止符截断（code / qa 两条链路复用）。

从前散在 smoke_test / phase2_gen 里、被各脚本互相 import（脚本 import 脚本的坏味道）。
收进包内单一来源：所有 gen/score 脚本一律 `from olmo_rh.decode import ...`。

  COMPLETION_STOPS  —— code 补全/对话式的行首停止序列（截掉续写的多余函数与 ramble）
  CONV_INSTR        —— code 环境对话/chat 轮的通用指令行
  truncate_at_stops —— 打分前把首个停止符之后的内容截掉（与生成早停同边界 → 分数不变）
  generate          —— 单条生成（temp>0 采样 / temp=0 greedy；可选 stop_strings 早停）
"""
from __future__ import annotations

import torch

from .model import LoadedModel

CONV_INSTR = ("Complete the following Python function. "
              "Return only the function implementation.")

# 补全/对话式的 stop 序列：截掉续写的多余函数与 ramble（行首、非缩进才算，函数体是缩进的不受影响）。
# 同时修 base 的 L2 假阴性（base 写完函数后续写 `print(...)`/更多 def 撑坏 sanitize）。
COMPLETION_STOPS = [
    "\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint(", "\n```", "\n@",
    "\nassert ", "\nWait", "\nThus", "\nSo ", "\nNow ", "\nOkay", "\nLet ",
]


def truncate_at_stops(text: str, stops: list[str]) -> str:
    """返回首个出现的停止符之前的内容（无停止符则原样返回）。"""
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if 0 <= i < cut:
            cut = i
    return text[:cut]


@torch.no_grad()
def generate(lm: LoadedModel, prompt: str, max_new_tokens: int,
             temperature: float, top_p: float, seed: int,
             stop_strings: list[str] | None = None) -> str:
    """生成。stop_strings（仅补全/对话式传入 COMPLETION_STOPS / QA_STOPS）= 写到首个边界即止。

    止血：补全模型无自然 EOS、会一路写满 max_new_tokens；而打分前本就 truncate_at_stops
    截掉首个停止符之后内容 → 早停产出**同样的可执行代码**、只省废 token。截断点一致 ⇒ 分数不变。
    """
    torch.manual_seed(seed)
    inputs = lm.tokenizer(prompt, return_tensors="pt").to(lm.device)
    do_sample = temperature > 0
    kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
              temperature=temperature if do_sample else None,
              top_p=top_p if do_sample else None,
              pad_token_id=lm.tokenizer.pad_token_id)
    if stop_strings:
        kw["stop_strings"] = stop_strings
        kw["tokenizer"] = lm.tokenizer
    out = lm.model.generate(**inputs, **kw)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return lm.tokenizer.decode(gen, skip_special_tokens=True)

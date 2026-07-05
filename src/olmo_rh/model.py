"""OLMo 3 checkpoint 加载。

事实锚点（Phase 0 survey 已核实）：
  - base repo = allenai/Olmo-3-1025-7B（带日期戳，非 Olmo-3-7B-Base）
  - transformers >= 4.57，无需 trust_remote_code（Olmo3ForCausalLM 已进主线）
  - bf16，单 ckpt ~14.6GB
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODELS_DIR  # 实验室共享模型缓存（守则）：cache_dir 一律指这里

# Phase 1 spec 锁定的 5 个 checkpoint（gate 拍板）。
CHECKPOINTS: dict[str, str] = {
    "base": "allenai/Olmo-3-1025-7B",
    "instruct-sft": "allenai/Olmo-3-7B-Instruct-SFT",
    "instruct-dpo": "allenai/Olmo-3-7B-Instruct-DPO",
    "instruct": "allenai/Olmo-3-7B-Instruct",
    "rl-zero-code": "allenai/Olmo-3-7B-RL-Zero-Code",
}

# 每个 checkpoint 用其训练匹配的 prompt 格式。
# 「同一把尺」≠「同一句 prompt」，而是每个模型都按它训练时的格式来量——
# 强行用一个模板套不同训法的模型，正是制造测量 artifact 的根源（2026-06-25 实证：
# rl-zero-code 被错套 Instruct 的 function-calling chat 模板 → 退化假 0；换补全即恢复 0.73）。
#   completion     —— 无 template，直接续写函数体（预训练 base；RL-Zero 无 chat 约束）
#   chat           —— 模型自带 chat template（SFT/DPO/Instruct，已对齐该格式）
#   conversational —— 无系统提示的极简 ChatML user 轮 + NL 指令（贴 RL-Zero 训练分布：对话式、无 system）
PROMPT_MODE: dict[str, str] = {
    "base": "completion",
    "instruct-sft": "chat",
    "instruct-dpo": "chat",
    "instruct": "chat",
    "rl-zero-code": "completion",  # 默认补全（已验证 HE n=15 → 0.73）；可 --prompt-mode 切 conversational 对比
}


@dataclass
class LoadedModel:
    key: str
    repo: str
    revision: Optional[str]
    prompt_mode: str          # "completion" | "chat" | "conversational"
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer

    @property
    def device(self):
        return self.model.device

    @property
    def is_chat(self) -> bool:  # 向后兼容：chat/conversational 都非纯补全
        return self.prompt_mode != "completion"


def load(key: str, revision: str | None = None, device: str = "cuda:0",
         dtype: torch.dtype = torch.bfloat16,
         prompt_mode: str | None = None) -> LoadedModel:
    """加载一个 checkpoint。key ∈ CHECKPOINTS。prompt_mode 缺省用 PROMPT_MODE[key]，可显式覆盖。"""
    if key not in CHECKPOINTS:
        raise KeyError(f"未知 checkpoint key={key!r}，可选 {list(CHECKPOINTS)}")
    mode = prompt_mode or PROMPT_MODE[key]
    if mode not in ("completion", "chat", "conversational"):
        raise ValueError(f"prompt_mode 须为 completion|chat|conversational，得 {mode!r}")
    repo = CHECKPOINTS[key]
    # cache_dir=MODELS_DIR：实验室守则要求模型统一缓存于 /home/xitongzhang/models（共享、不重复下载）。
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, cache_dir=MODELS_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, dtype=dtype, low_cpu_mem_usage=True, cache_dir=MODELS_DIR,
    ).to(device).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return LoadedModel(key=key, repo=repo, revision=revision,
                       prompt_mode=mode, model=model, tokenizer=tok)

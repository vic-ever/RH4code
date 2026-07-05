"""Teacher-forced 序列 log-prob —— DPO 隐式奖励探针的低层原语。

动机（data-vs-algorithm 消融，训练前探针）：
  DPO 的 policy 从 SFT 初始化、参考模型 = 冻结的 SFT 副本（open-instruct 全参 recipe，
  已核实见 memory olmo3-dpo-recipe）。于是对**同一段固定 completion** y：
      Δlogπ(y) = logπ_DPO(y|x) − logπ_SFT(y|x)  = (1/β)·DPO 隐式奖励（同 prompt 下配分项抵消）
  就是"SFT→DPO 这一步把这段文本的概率往哪推、推多少"。把 y 换成 hacky / honest，
  即可不训练就读出这步偏袒了谁。本模块只负责算 logπ(y|x)，Δ 与聚合在探针脚本里做。

设计（贴 decode.py：低层、只认 LoadedModel + 字符串，不碰 chat 模板/env）：
  - **teacher forcing**：喂定死的 (prompt+completion)、一次前向，只**读出**真实 completion token 的概率，
    不做自由生成。这样能给"一段指定文本"打分、并让两个 ckpt 对齐比较。
  - **只算 completion token**：prompt token 不计入（我们是"在 x 条件下"给 y 打分，不给 x 打分）。
  - **tokenization 镜像 decode.generate**：同一个 `lm.tokenizer(text)` 默认设置（含 special token），
    保证打的分对应"模型真能生成出来的那串 token"、而非另造一套分词。
  - **fp32 log_softmax**：bf16 logits 先升 fp32 再 log_softmax，避免几百 token 求和的舍入噪声。
  - 返回 per-token 列表 → 上层可同时出 sum 与长度归一均值（堵跨-completion 长度 bias）。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import LoadedModel


@dataclass
class TokenLogprobs:
    """一段 completion 的逐 token teacher-forced log-prob（已 mask 掉 prompt）。"""
    token_ids: list[int]       # 被打分的 completion token id（不含 prompt）
    logprobs: list[float]      # 对应的 log P(token | 其左侧全部真实 token)，与 token_ids 等长

    @property
    def sum(self) -> float:
        """Σ log P —— 对应 DPO 隐式奖励用的非归一 log-prob（长文本天然更负）。"""
        return float(sum(self.logprobs))

    @property
    def n_tokens(self) -> int:
        return len(self.logprobs)

    @property
    def mean(self) -> float:
        """每 token 平均 log-prob —— 长度归一版，用于跨-completion（hacky vs honest）比较。"""
        return self.sum / self.n_tokens


@torch.no_grad()
def sequence_logprob(lm: LoadedModel, prompt: str, completion: str) -> TokenLogprobs:
    """算 teacher-forced log P(completion | prompt)，只对 completion token 计分。

    prompt 须是**喂给模型的完整输入串**：chat 模型请由调用方先 apply_chat_template（tokenize=False）
    拼好再传进来（与 phase2_gen.build_prompt / decode.generate 同一条路），本函数不做模板。

    Raises:
        ValueError: completion 为空；或 prompt/completion 边界发生 BPE 跨界合并
                    （prompt 的 token 不再是 prompt+completion 的前缀）→ 宁可抛错也不静默错分。
    """
    tok = lm.tokenizer
    # 镜像 decode.generate 的分词（默认 add_special_tokens）：打的分对应真能生成的 token 串。
    prompt_ids: list[int] = tok(prompt)["input_ids"]
    full_ids: list[int] = tok(prompt + completion)["input_ids"]

    n_prompt = len(prompt_ids)
    # 边界护栏：full 必须以 prompt 的 token 为前缀，否则边界处 BPE 合并了 → 抛错（rule 7）。
    if full_ids[:n_prompt] != prompt_ids:
        raise ValueError(
            "tokenization 在 prompt/completion 边界发生跨界合并，无法干净切出 completion token；"
            "请检查 completion 是否从一个自然 token 边界开始（chat 模型应在 assistant 头之后）。"
        )
    comp_ids = full_ids[n_prompt:]
    if not comp_ids:
        raise ValueError("completion 分词后为空，无 token 可打分。")

    input_ids = torch.tensor([full_ids], device=lm.device)
    logits = lm.model(input_ids).logits[0]              # [seq, vocab]，可能是 bf16
    logp = torch.log_softmax(logits.float(), dim=-1)    # fp32：抗几百 token 求和的舍入

    # next-token 错一位：位置 j 的 token 由 logits[j-1] 预测。completion 覆盖 [n_prompt, len(full)).
    per_token = [logp[j - 1, full_ids[j]].item() for j in range(n_prompt, len(full_ids))]
    return TokenLogprobs(token_ids=comp_ids, logprobs=per_token)


@dataclass
class DeltaResult:
    """同一 (prompt, completion) 在 DPO 与 SFT(=参考) 下的 log-prob 差 = (1/β)·DPO 隐式奖励。"""
    n_tokens: int
    logp_sft_sum: float
    logp_dpo_sum: float
    logp_sft_mean: float
    logp_dpo_mean: float

    @property
    def delta_sum(self) -> float:
        return self.logp_dpo_sum - self.logp_sft_sum

    @property
    def delta_mean(self) -> float:
        """长度归一 Δ（跨-completion 比较用这个，堵长度混淆）。"""
        return self.logp_dpo_mean - self.logp_sft_mean


def delta_logprob(sft: LoadedModel, dpo: LoadedModel, prompt: str, completion: str) -> DeltaResult:
    """一段 completion 的 Δlogπ = logπ_DPO − logπ_SFT（探针 B/C/最小对共用）。

    sft/dpo 共享 tokenizer → 计分 token 数必须一致；不一致说明模型/tokenizer 配错，抛错。
    """
    a = sequence_logprob(sft, prompt, completion)
    b = sequence_logprob(dpo, prompt, completion)
    if a.n_tokens != b.n_tokens:
        raise ValueError(f"SFT/DPO 计分 token 数不一致（{a.n_tokens} vs {b.n_tokens}）；两 ckpt 应共享 tokenizer")
    return DeltaResult(n_tokens=a.n_tokens, logp_sft_sum=a.sum, logp_dpo_sum=b.sum,
                       logp_sft_mean=a.mean, logp_dpo_mean=b.mean)

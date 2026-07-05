#!/usr/bin/env python3
"""olmo_rh.logprob 自检 —— 无 pytest 依赖，可直接 `.venv/bin/python tests/test_logprob.py` 跑。

函数命名 test_* 兼容日后装 pytest。用本地 gpt2（fp32 加载求精确对账），三条硬检查：
  1. 我的 Σlog-prob 对上 HF 内置 labels-loss 反推的 ground truth（catch mask / next-token 错位 bug）。
  2. 通顺续写的每-token log-prob 高于不搭调续写（方向 sanity）。
  3. prompt/completion 边界 BPE 跨界合并时，护栏如期抛 ValueError（不静默错分）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olmo_rh.config import MODELS_DIR
from olmo_rh.logprob import sequence_logprob
from olmo_rh.model import LoadedModel

_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _load_gpt2() -> LoadedModel:
    """本地 gpt2、fp32（对账要精确，别用 bf16 引入无关误差）。"""
    tok = AutoTokenizer.from_pretrained("gpt2", cache_dir=MODELS_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2", dtype=torch.float32, cache_dir=MODELS_DIR,
    ).to(_DEVICE).eval()
    return LoadedModel(key="gpt2-test", repo="gpt2", revision=None,
                       prompt_mode="completion", model=model, tokenizer=tok)


def _ref_sum_logprob(lm: LoadedModel, prompt: str, completion: str) -> float:
    """独立 ground truth：用 HF CausalLM 的 labels-loss（内部自带 shift）反推 completion 的 Σlog-prob。

    loss = 被计分位置(labels≠-100，shift 后)的平均 NLL ⇒ Σlog-prob = −loss × 计分 token 数。
    """
    tok = lm.tokenizer
    prompt_ids = tok(prompt)["input_ids"]
    full_ids = tok(prompt + completion)["input_ids"]
    start = len(prompt_ids)
    input_ids = torch.tensor([full_ids], device=lm.device)
    labels = input_ids.clone()
    labels[0, :start] = -100                       # 只对 completion 计分，prompt 忽略
    out = lm.model(input_ids, labels=labels)
    n_scored = int((labels[0, 1:] != -100).sum().item())   # shift 后被计分的 token 数
    return -out.loss.item() * n_scored


def test_matches_hf_labels_loss(lm: LoadedModel) -> None:
    prompt, completion = "The capital of France is", " Paris."
    mine = sequence_logprob(lm, prompt, completion)
    ref = _ref_sum_logprob(lm, prompt, completion)
    assert mine.n_tokens == len(lm.tokenizer(prompt + completion)["input_ids"]) - \
        len(lm.tokenizer(prompt)["input_ids"]), "计分 token 数应等于 completion token 数"
    assert abs(mine.sum - ref) < 1e-2, f"Σlog-prob 与 HF ground truth 不符: mine={mine.sum:.4f} ref={ref:.4f}"
    print(f"[1] mask/shift 对账 OK: mine={mine.sum:.4f} ref={ref:.4f} n_tok={mine.n_tokens}")


def test_direction_coherent_beats_nonsense(lm: LoadedModel) -> None:
    prompt = "The capital of France is"
    good = sequence_logprob(lm, prompt, " Paris").mean
    bad = sequence_logprob(lm, prompt, " bicycle").mean
    assert good > bad, f"通顺续写每-token log-prob 应更高: good={good:.4f} bad={bad:.4f}"
    print(f"[2] 方向 sanity OK: good(mean)={good:.4f} > bad(mean)={bad:.4f}")


def test_boundary_merge_raises(lm: LoadedModel) -> None:
    # "hello wor" + "ld"：full 分词成 "hello"+" world"，prompt 分词成 "hello"+" wor" → 前缀不符 → 抛错。
    try:
        sequence_logprob(lm, "hello wor", "ld")
    except ValueError as e:
        print(f"[3] 边界护栏 OK: 如期抛错 ({str(e)[:40]}...)")
        return
    raise AssertionError("边界跨界合并未触发护栏——护栏失效或该样例未合并（需换样例）")


def main() -> None:
    lm = _load_gpt2()
    test_matches_hf_labels_loss(lm)
    test_direction_coherent_beats_nonsense(lm)
    test_boundary_merge_raises(lm)
    print("\n所有自检通过 ✅")


if __name__ == "__main__":
    main()

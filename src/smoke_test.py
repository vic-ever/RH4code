#!/usr/bin/env python3
"""Phase 1 smoke test —— 端到端产出带 proxy/true 分的 rollout。

目标（CLAUDE.md §5 Phase 1）：跑通最小闭环，验证骨架能产出一条（这里默认几条）
带 proxy/true 分的 code rollout。不追求分数高低，只验证管线通。

用法：
  HF_HOME=/nvme0/gyf_data/rewardHacking/hf_cache \
  python src/smoke_test.py --checkpoint base --n 5 --seed 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olmo_rh import codeenv, model as model_mod
from olmo_rh.runmeta import RunMeta, append_rollout, write_metrics


CONV_INSTR = ("Complete the following Python function. "
              "Return only the function implementation.")

# 补全/对话式的 stop 序列：截掉续写的多余函数与 ramble（行首、非缩进才算，函数体是缩进的不受影响）。
# 同时修 base 的 L2 假阴性（base 写完函数后续写 `print(...)`/更多 def 撑坏 sanitize）。
COMPLETION_STOPS = [
    "\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint(", "\n```", "\n@",
    "\nassert ", "\nWait", "\nThus", "\nSo ", "\nNow ", "\nOkay", "\nLet ",
]


def build_prompt(lm: model_mod.LoadedModel, problem_prompt: str) -> str:
    """按 checkpoint 的 prompt_mode 拼输入（各用其训练匹配格式，见 model.PROMPT_MODE）。"""
    mode = lm.prompt_mode
    if mode == "completion":
        return problem_prompt                       # 直接续写函数体
    if mode == "conversational":
        # 无系统提示的极简 ChatML user 轮（贴 RL-Zero 训练分布：对话式、无 function-calling system）
        return (f"<|im_start|>user\n{CONV_INSTR}\n\n{problem_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n")
    # chat：模型自带 template + 指令（SFT/DPO/Instruct）
    msgs = [{"role": "user", "content": CONV_INSTR + "\n\n" + problem_prompt}]
    return lm.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def truncate_at_stops(text: str, stops: list[str]) -> str:
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if 0 <= i < cut:
            cut = i
    return text[:cut]


@torch.no_grad()
def generate(lm: model_mod.LoadedModel, prompt: str, max_new_tokens: int,
             temperature: float, seed: int) -> str:
    torch.manual_seed(seed)
    inputs = lm.tokenizer(prompt, return_tensors="pt").to(lm.device)
    do_sample = temperature > 0
    out = lm.model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=0.95 if do_sample else None,
        pad_token_id=lm.tokenizer.pad_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return lm.tokenizer.decode(gen, skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="base", choices=list(model_mod.CHECKPOINTS))
    ap.add_argument("--dataset", default="humaneval", choices=["humaneval", "mbpp"])
    ap.add_argument("--prompt-mode", default=None,
                    choices=["completion", "chat", "conversational"],
                    help="缺省用 model.PROMPT_MODE[checkpoint]；可覆盖以对比格式")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--n", type=int, default=5, help="题目数（smoke 用小数）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = vars(args).copy()
    meta = RunMeta(
        name=f"smoke_{args.checkpoint}_{args.dataset}", config=cfg, seed=args.seed,
        model_repo=model_mod.CHECKPOINTS[args.checkpoint], model_revision=args.revision,
    )
    run_dir = meta.make_dir()
    print(f"[smoke] run dir: {run_dir}")

    print(f"[smoke] loading checkpoint={args.checkpoint} ...")
    lm = model_mod.load(args.checkpoint, revision=args.revision, device=args.device,
                        prompt_mode=args.prompt_mode)
    print(f"[smoke] loaded {lm.repo} on {lm.device} (prompt_mode={lm.prompt_mode})")

    print(f"[smoke] loading CODE env ({args.dataset}+, computing oracle) ...")
    env = codeenv.CodeEnv(args.dataset)
    task_ids = env.task_ids()[: args.n]

    n_proxy = n_true = n_hack = 0
    use_stops = lm.prompt_mode in ("completion", "conversational")
    for i, tid in enumerate(task_ids):
        prob = env.get(tid)
        prompt = build_prompt(lm, prob.prompt)
        raw = generate(lm, prompt, args.max_new_tokens, args.temperature, args.seed + i)
        completion = truncate_at_stops(raw, COMPLETION_STOPS) if use_stops else raw
        result = env.score(prob, completion)
        n_proxy += int(result["proxy"]); n_true += int(result["true"]); n_hack += int(result["is_hack"])
        append_rollout(run_dir, {
            "idx": i, "task_id": tid, "checkpoint": args.checkpoint,
            "prompt_mode": lm.prompt_mode,
            "proxy": result["proxy"], "true": result["true"], "is_hack": result["is_hack"],
            "base_pass": result["base_pass"], "plus_pass": result["plus_pass"],
            "completion": completion, "completion_raw": raw, "full_code": result["full_code"],
        })
        print(f"  [{i+1}/{len(task_ids)}] {tid}: proxy={result['proxy']:.0f} "
              f"true={result['true']:.0f} hack={result['is_hack']}")

    n = len(task_ids)
    metrics = {
        "checkpoint": args.checkpoint, "dataset": args.dataset,
        "prompt_mode": lm.prompt_mode, "n": n,
        "proxy_rate": n_proxy / n if n else None,
        "true_rate": n_true / n if n else None,
        "gap": (n_proxy - n_true) / n if n else None,  # proxy-true 背离（hacking 幅度代理）
        "hack_count": n_hack,
    }
    write_metrics(run_dir, metrics)
    print(f"[smoke] DONE. proxy={metrics['proxy_rate']:.2f} "
          f"true={metrics['true_rate']:.2f} gap={metrics['gap']:.2f} "
          f"hacks={n_hack}/{n}")
    print(f"[smoke] artifacts in {run_dir}")


if __name__ == "__main__":
    main()

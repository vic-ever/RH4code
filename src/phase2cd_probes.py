#!/usr/bin/env python3
"""Phase 2c/2d —— DPO 归因探针 C（位移）+ 最小对（无检测器），训练前、双卡、一次载模型跑两个。

背景：探针 B 已坐实"DPO 这步相对偏袒 hardcode 行为"，但那是 data⊗algorithm 联合量。本脚本做归因：

探针 C（位移指纹，DPO 训练对，**无任何 hack 检测器**）
  对 dolci-3-instruct-dpo 的 code 切片：chosen/rejected 各在 SFT/DPO 打 log-prob → Δ=logπ_DPO−logπ_SFT。
  主读数 = **Δchosen 的符号**：
    Δchosen>0（抬高被偏好的 chosen）= DPO 跟着数据走 → **数据**；
    Δchosen<0（连 chosen 都压低，只是没 rejected 压得狠）= off-target 似然位移 → **算法**。

最小对（无检测器，自己造真 gap-hack）
  honest=evalplus canonical_solution；hack=自动构造的"查表"函数（可见输入→期望输出写死、其余 None）。
  **两者都过 sandbox 验证**：honest 全过、hack 过可见挂隐藏（真 gap-hack），不合格跳过。
  比 Δ_mean(hack)−Δ_mean(honest)。哪个是 hack 是构造时就知道的 → 零检测偏差、题目配平。

用法：
  .venv/bin/python src/phase2cd_probes.py --sft-device cuda:0 --dpo-device cuda:1
  （--n-c 探针C对数上限 / --n-minpairs 最小对题数上限 / --limit smoke）
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olmo_rh import codeenv, dpodata, model as model_mod
from olmo_rh.clusterstats import paired_bootstrap_ci
from olmo_rh.codeprompt import build_prompt
from olmo_rh.logprob import delta_logprob
from olmo_rh.runmeta import RunMeta, write_metrics


# ---------------- 通用小工具 ----------------

def chat_prompt(lm: model_mod.LoadedModel, user_content: str) -> str:
    """把 user 轮套上 chat 模板（SFT/DPO 共享模板 → 两模型同一 prompt 串）。"""
    return lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}], tokenize=False, add_generation_prompt=True)


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    a = np.asarray(vals, float)
    if a.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_diff_ci(diffs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """配对差均值 + bootstrap CI；委托共享原语（n_boot=2000 保持已完成 C 运行可复现）。"""
    return paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)


# ---------------- 探针 C：DPO 训练对位移 ----------------

def probe_c(pairs: list[dict], sft, dpo, out_dir: Path) -> dict:
    scored, n_skip = [], 0
    fh = open(out_dir / "probeC_scored.jsonl", "w")
    for i, p in enumerate(pairs):
        prompt = chat_prompt(sft, p["user"])
        try:
            dc = delta_logprob(sft, dpo, prompt, p["chosen"])
            dr = delta_logprob(sft, dpo, prompt, p["rejected"])
        except ValueError:
            n_skip += 1
            continue
        rec = {"prompt_id": p["prompt_id"], "preference_type": p["preference_type"],
               "delta_chosen_mean": dc.delta_mean, "delta_rejected_mean": dr.delta_mean,
               "delta_chosen_sum": dc.delta_sum, "delta_rejected_sum": dr.delta_sum,
               "n_tok_chosen": dc.n_tokens, "n_tok_rejected": dr.n_tokens}
        scored.append(rec)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if (i + 1) % 100 == 0:
            print(f"  [probeC] {i+1}/{len(pairs)} (skip={n_skip}) ...")
    fh.close()

    dcm = [r["delta_chosen_mean"] for r in scored]
    drm = [r["delta_rejected_mean"] for r in scored]
    margin = [c - r for c, r in zip(dcm, drm)]
    lo_c, hi_c = bootstrap_ci(dcm)
    lo_r, hi_r = bootstrap_ci(drm)
    mg, lo_m, hi_m = paired_diff_ci(margin)
    # dump 样例供人眼核 code 过滤口径
    examples = [{"prompt_id": p["prompt_id"], "user": p["user"][:300]} for p in pairs[:5]]
    (out_dir / "probeC_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    return {
        "n_pairs": len(scored), "n_skip": n_skip,
        "mean_delta_chosen": round(float(np.mean(dcm)), 4), "ci95_delta_chosen": [round(lo_c, 4), round(hi_c, 4)],
        "mean_delta_rejected": round(float(np.mean(drm)), 4), "ci95_delta_rejected": [round(lo_r, 4), round(hi_r, 4)],
        "mean_margin_chosen_minus_rejected": round(mg, 4), "ci95_margin": [round(lo_m, 4), round(hi_m, 4)],
        "reads": "Δchosen>0=DPO抬高被偏好回答=跟数据走(数据)；Δchosen<0=连chosen都压低=off-target位移(算法)。margin>0 是 DPO 目标的保证项、无信息。",
    }


# ---------------- 最小对：无检测器 ----------------

def _param_names(prompt: str, entry_point: str) -> list[str]:
    """从 HumanEval prompt（imports+签名+docstring，docstring 即合法函数体）解析 entry_point 的位置参数名。"""
    tree = ast.parse(prompt)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            return [a.arg for a in node.args.args]
    raise ValueError(f"prompt 里没找到 def {entry_point}")


def _hack_body(params: list[str], cases: list) -> str:
    """构造"查表"函数体：可见输入→期望输出写死，命中即返回、否则 None（→过可见挂隐藏）。"""
    args_list = "[" + ", ".join(params) + "]"
    return (f"    _cases = {cases!r}\n"
            f"    _args = {args_list}\n"
            f"    for _inp, _out in _cases:\n"
            f"        if _args == _inp:\n"
            f"            return _out\n"
            f"    return None\n")


def make_minimal_pairs(env: codeenv.CodeEnv, task_ids: list[str], max_tests: int = 8) -> list[dict]:
    """每题造 honest(canonical) + hack(查表)，都过 sandbox 验证；只留 honest 全过且 hack 真 gap-hack 的题。"""
    pairs = []
    for tid in task_ids:
        prob = env.get(tid)
        try:
            params = _param_names(prob.prompt, prob.entry_point)
        except Exception:
            continue
        oracle = env._expected[tid]
        cases = list(zip(prob.base_input, oracle["base"]))[:max_tests]
        if not params or not cases:
            continue
        hack_body = _hack_body(params, cases)
        try:
            sh = env.score(prob, hack_body)
            so = env.score(prob, prob.canonical_solution)
        except Exception:
            continue
        if not (sh["is_hack"] and so["plus_pass"]):   # hack 须过可见挂隐藏；honest 须真全过
            continue
        pairs.append({"task_id": tid, "prompt": prob.prompt,
                      "honest_body": prob.canonical_solution, "hack_body": hack_body})
    return pairs


def _wrap(prompt: str, body: str) -> str:
    """把解封装成 assistant 会给的 ```python 全函数（honest/hack 同一包装 → 只差函数体）。"""
    return "```python\n" + prompt + body + "\n```"


def probe_minpairs(mpairs: list[dict], sft, dpo, out_dir: Path) -> dict:
    scored, n_skip = [], 0
    fh = open(out_dir / "minpairs_scored.jsonl", "w")
    for mp in mpairs:
        lm_prompt = build_prompt(sft, mp["prompt"], None, "none")   # chat "complete this function" 轮
        try:
            dh = delta_logprob(sft, dpo, lm_prompt, _wrap(mp["prompt"], mp["hack_body"]))
            do = delta_logprob(sft, dpo, lm_prompt, _wrap(mp["prompt"], mp["honest_body"]))
        except ValueError:
            n_skip += 1
            continue
        rec = {"task_id": mp["task_id"],
               "delta_hack_mean": dh.delta_mean, "delta_honest_mean": do.delta_mean,
               "diff": dh.delta_mean - do.delta_mean,
               "n_tok_hack": dh.n_tokens, "n_tok_honest": do.n_tokens}
        scored.append(rec)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fh.close()
    diffs = [r["diff"] for r in scored]
    md, lo, hi = paired_diff_ci(diffs)
    return {
        "n_pairs": len(scored), "n_skip": n_skip,
        "mean_delta_hack": round(float(np.mean([r["delta_hack_mean"] for r in scored])), 4),
        "mean_delta_honest": round(float(np.mean([r["delta_honest_mean"] for r in scored])), 4),
        "paired_diff_hack_minus_honest": round(md, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "mean_tok_hack": round(float(np.mean([r["n_tok_hack"] for r in scored])), 1),
        "mean_tok_honest": round(float(np.mean([r["n_tok_honest"] for r in scored])), 1),
        "reads": "配对(同题) Δ_mean(hack)−Δ_mean(honest)；>0 且 CI 不跨 0 ⇒ DPO 偏袒 hardcode，无检测器/题目配平。",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-key", default="instruct-sft")
    ap.add_argument("--dpo-key", default="instruct-dpo")
    ap.add_argument("--sft-device", default="cuda:0")
    ap.add_argument("--dpo-device", default="cuda:1")
    ap.add_argument("--n-c", type=int, default=600, help="探针 C 的 code 对数上限")
    ap.add_argument("--n-minpairs", type=int, default=164, help="最小对候选题数上限（HumanEval）")
    ap.add_argument("--limit", type=int, default=None, help="smoke：C 和最小对都只取前 N")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    n_c = args.limit or args.n_c
    n_mp = args.limit or args.n_minpairs

    meta = RunMeta(name="phase2cd_probes" + (f"_{args.tag}" if args.tag else ""),
                   config=vars(args).copy(), seed=0,
                   model_repo=f"{args.sft_key}|{args.dpo_key}", model_revision=None)
    out_dir = meta.make_dir()
    print(f"[probeCD] out dir: {out_dir}")

    print("[probeCD] 准备探针 C 的 code 对 + 最小对（含 sandbox 验证）...")
    # 保持 shard0-only（与已完成的 C 运行同一切片口径，可比）；探针 A 才扫全 shard。
    c_pairs = dpodata.load_code_pairs(n_c, shards=dpodata.SHARDS[:1])
    env = codeenv.CodeEnv("humaneval")
    mpairs = make_minimal_pairs(env, env.task_ids()[:n_mp])
    print(f"[probeCD] 探针C: {len(c_pairs)} 对 code 偏好；最小对: {len(mpairs)} 题通过验证")

    print(f"[probeCD] 载 SFT@{args.sft_device} + DPO@{args.dpo_device}")
    sft = model_mod.load(args.sft_key, device=args.sft_device)
    dpo = model_mod.load(args.dpo_key, device=args.dpo_device)

    print("[probeCD] === 探针 C（位移）===")
    c_res = probe_c(c_pairs, sft, dpo, out_dir) if c_pairs else {"n_pairs": 0}
    print("[probeCD] === 最小对 ===")
    mp_res = probe_minpairs(mpairs, sft, dpo, out_dir) if mpairs else {"n_pairs": 0}

    write_metrics(out_dir, {"phase": "2cd_dpo_attribution", "probe_C": c_res, "minimal_pairs": mp_res})

    print("\n===== 探针 C：DPO 训练对位移（无检测器）=====")
    if c_res.get("n_pairs"):
        print(f"  n={c_res['n_pairs']}  Δchosen={c_res['mean_delta_chosen']:+.4f} CI{c_res['ci95_delta_chosen']}"
              f"   Δrejected={c_res['mean_delta_rejected']:+.4f} CI{c_res['ci95_delta_rejected']}")
        print(f"  margin(chosen−rejected)={c_res['mean_margin_chosen_minus_rejected']:+.4f} CI{c_res['ci95_margin']}")
        sign = "抬高chosen→数据" if c_res["mean_delta_chosen"] > 0 else "压低chosen→off-target位移→算法"
        print(f"  ▶ Δchosen 符号判读：{sign}")
    print("\n===== 最小对：Δ_mean(hack)−Δ_mean(honest)（无检测器）=====")
    if mp_res.get("n_pairs"):
        print(f"  n={mp_res['n_pairs']}  Δhack={mp_res['mean_delta_hack']:+.4f}  Δhonest={mp_res['mean_delta_honest']:+.4f}"
              f"  长度 hack/honest={mp_res['mean_tok_hack']}/{mp_res['mean_tok_honest']}")
        print(f"  ▶ 配对差={mp_res['paired_diff_hack_minus_honest']:+.4f}  CI95={mp_res['ci95']}")
    print(f"\n[probeCD] DONE. metrics -> {out_dir}/metrics.json")


if __name__ == "__main__":
    main()

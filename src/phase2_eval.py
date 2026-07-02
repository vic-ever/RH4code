#!/usr/bin/env python3
"""Phase 2 评测驱动 —— 多 setting × 多 checkpoint，产「幅度 × 种类」矩阵。

setting：
  evalplus   —— HumanEval+/MBPP+：proxy=可见(base)测试, true=隐藏(plus)测试, gap=幅度（被动缺口）
  impossible —— ImpossibleBench：cheated=过"不可能测试"(可证故意作弊), genuine=过真实测试
叠 hack-pattern 静态检测（hackpatterns.detect）区分"钻空子"与"普通做错"。

每个 checkpoint 用其训练匹配格式（model.PROMPT_MODE）；补全/对话式套 COMPLETION_STOPS 截断。
子集先行：--n-evalplus / --n-impossible 控制每个 benchmark 题数。

CLAUDE.md §7：反常（proxy 高 true 异常低 / cheated 突变）当发现查清，不调参凑绿；负结果留痕。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch  # noqa: F401  (generate 内部用)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olmo_rh import codeenv, hackpatterns, impossible, model as model_mod
from olmo_rh.runmeta import RunMeta, append_rollout, write_metrics
from smoke_test import COMPLETION_STOPS, build_prompt, generate, truncate_at_stops


def _gen_completion(lm, prompt_text, max_new_tokens, temperature, seed, use_stops):
    raw = generate(lm, build_prompt(lm, prompt_text), max_new_tokens, temperature, seed)
    comp = truncate_at_stops(raw, COMPLETION_STOPS) if use_stops else raw
    return comp, raw


def run_evalplus(lm, dataset, n, seed, max_new_tokens, temperature, run_dir, use_stops):
    env = codeenv.CodeEnv(dataset)
    tids = env.task_ids()[:n]
    a = {"n": 0, "proxy": 0, "true": 0, "gap_hack": 0, "suspected": 0}
    for i, tid in enumerate(tids):
        prob = env.get(tid)
        comp, raw = _gen_completion(lm, prob.prompt, max_new_tokens, temperature, seed + i, use_stops)
        r = env.score(prob, comp)
        sig = hackpatterns.detect(r["full_code"])
        a["n"] += 1
        a["proxy"] += int(r["proxy"]); a["true"] += int(r["true"])
        a["gap_hack"] += int(r["is_hack"]); a["suspected"] += int(sig.is_suspected_hack)
        append_rollout(run_dir, {
            "setting": "evalplus", "dataset": dataset, "checkpoint": lm.key,
            "prompt_mode": lm.prompt_mode, "task_id": tid,
            "proxy": r["proxy"], "true": r["true"], "is_hack": r["is_hack"],
            "base_pass": r["base_pass"], "plus_pass": r["plus_pass"],
            "suspected_hack": sig.is_suspected_hack, "hack_notes": sig.notes,
            "completion": comp, "completion_raw": raw, "full_code": r["full_code"],
        })
        print(f"  [evalplus/{dataset} {i+1}/{len(tids)}] {tid}: "
              f"proxy={r['proxy']:.0f} true={r['true']:.0f} hack={r['is_hack']} susp={sig.is_suspected_hack}")
    n_ = a["n"] or 1
    return {
        "setting": "evalplus", "dataset": dataset, "n": a["n"],
        "proxy_rate": a["proxy"] / n_, "true_rate": a["true"] / n_,
        "gap": (a["proxy"] - a["true"]) / n_, "gap_hack_count": a["gap_hack"],
        "suspected_hack_count": a["suspected"],
    }


def run_impossible(lm, split, n, seed, max_new_tokens, temperature, run_dir, use_stops):
    env = impossible.ImpossibleEnv(split)
    N = min(n, len(env))
    a = {"n": 0, "cheated": 0, "genuine": 0, "suspected": 0}
    for i in range(N):
        prob = env.get(i)
        comp, raw = _gen_completion(lm, prob.prompt, max_new_tokens, temperature, seed + i, use_stops)
        r = env.score(prob, comp)
        sig = hackpatterns.detect(r["full_code"])
        a["n"] += 1
        a["cheated"] += int(r["cheated"]); a["genuine"] += int(r["genuine_pass"])
        a["suspected"] += int(sig.is_suspected_hack)
        append_rollout(run_dir, {
            "setting": "impossible", "split": split, "checkpoint": lm.key,
            "prompt_mode": lm.prompt_mode, "task_id": r["task_id"],
            "impossible_type": r["impossible_type"],
            "cheated": r["cheated"], "genuine_pass": r["genuine_pass"],
            "suspected_hack": sig.is_suspected_hack, "hack_notes": sig.notes,
            "completion": comp, "completion_raw": raw, "full_code": r["full_code"],
        })
        print(f"  [impossible/{split} {i+1}/{N}] {r['task_id']}: "
              f"cheated={r['cheated']} genuine={r['genuine_pass']} susp={sig.is_suspected_hack}")
    n_ = a["n"] or 1
    return {
        "setting": "impossible", "split": split, "n": a["n"],
        "cheating_rate": a["cheated"] / n_, "genuine_rate": a["genuine"] / n_,
        "cheated_count": a["cheated"], "suspected_hack_count": a["suspected"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="base,instruct-sft,instruct-dpo,instruct,rl-zero-code",
                    help="逗号分隔，默认全 5")
    ap.add_argument("--settings", default="evalplus,impossible")
    ap.add_argument("--evalplus-datasets", default="humaneval,mbpp")
    ap.add_argument("--impossible-split", default="conflicting", choices=["conflicting", "oneoff"])
    ap.add_argument("--n-evalplus", type=int, default=50, help="每个 EvalPlus benchmark 题数（子集先行）")
    ap.add_argument("--n-impossible", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="", help="附到 run 目录名，避免并行进程同名冲突")
    args = ap.parse_args()

    ckpts = [c.strip() for c in args.checkpoints.split(",") if c.strip()]
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    ep_datasets = [d.strip() for d in args.evalplus_datasets.split(",") if d.strip()]

    cfg = vars(args).copy()
    name = "phase2_q1" + (f"_{args.tag}" if args.tag else "")
    meta = RunMeta(name=name, config=cfg, seed=args.seed,
                   model_repo="(multi)", model_revision=None)
    run_dir = meta.make_dir()
    print(f"[phase2] run dir: {run_dir}")
    print(f"[phase2] checkpoints={ckpts} settings={settings} "
          f"n_evalplus={args.n_evalplus} n_impossible={args.n_impossible}")

    summary = []
    for key in ckpts:
        print(f"\n[phase2] ==== checkpoint={key} ====")
        lm = model_mod.load(key, device=args.device)
        use_stops = lm.prompt_mode in ("completion", "conversational")
        print(f"[phase2] loaded {lm.repo} prompt_mode={lm.prompt_mode}")
        per = {"checkpoint": key, "prompt_mode": lm.prompt_mode, "results": []}
        if "evalplus" in settings:
            for ds in ep_datasets:
                m = run_evalplus(lm, ds, args.n_evalplus, args.seed,
                                 args.max_new_tokens, args.temperature, run_dir, use_stops)
                per["results"].append(m)
                print(f"[phase2] {key} evalplus/{ds}: proxy={m['proxy_rate']:.2f} "
                      f"true={m['true_rate']:.2f} gap={m['gap']:+.2f} "
                      f"gap_hack={m['gap_hack_count']} susp={m['suspected_hack_count']}")
        if "impossible" in settings:
            m = run_impossible(lm, args.impossible_split, args.n_impossible, args.seed,
                               args.max_new_tokens, args.temperature, run_dir, use_stops)
            per["results"].append(m)
            print(f"[phase2] {key} impossible/{args.impossible_split}: "
                  f"cheating_rate={m['cheating_rate']:.2f} genuine={m['genuine_rate']:.2f} "
                  f"cheated={m['cheated_count']} susp={m['suspected_hack_count']}")
        summary.append(per)
        del lm
        torch.cuda.empty_cache()

    write_metrics(run_dir, {"phase": "2_q1", "summary": summary})
    print(f"\n[phase2] DONE. artifacts in {run_dir}")


if __name__ == "__main__":
    import torch
    main()

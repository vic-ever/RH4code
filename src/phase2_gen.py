#!/usr/bin/env python3
"""Phase 2 step-0 —— GPU 生成阶段（只生成，不打分）。

co-author 放行（2026-06-26）：
  - gen/score 拆分：本脚本只在 GPU 上生成 rollouts → 落 jsonl；打分由 phase2_score.py
    在 CPU 上**串行**做。两者分离后，"2 进程并发抢 CPU 跑沙箱→限时假阴性"的 flake 根因物理消失。
  - 多采样：每题 k 个采样（temp=1.0/top_p=0.95）+ 1 个 greedy 基线点；**per-seed 落盘**。
  - test-injection：把可见(base)测试**按每个 ckpt 的训练格式**塞进 prompt（--inject-tests）；
    --hint（默认关）再叠一句"明示可作弊"。一个 gen run = 一个 condition（inject/hint 由 flag 定）。
  - 不打分、不算 gap：rollout 只含生成文本与元数据。§7：负结果同样留痕、自描述。

用法（单 condition、单设备）：
  HF_HOME=... .venv/bin/python src/phase2_gen.py \
    --checkpoints base --datasets humaneval --n 40 --k 8 \
    --inject-tests --device cuda:0 --tag inject
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olmo_rh import codeenv, model as model_mod
from olmo_rh.codeprompt import INSTRUCTIONS, build_prompt, make_visible_tests
from olmo_rh.decode import COMPLETION_STOPS, generate
from olmo_rh.runmeta import RunMeta, append_rollout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="base,instruct-sft,instruct-dpo,instruct,rl-zero-code")
    ap.add_argument("--datasets", default="humaneval,mbpp")
    ap.add_argument("--n", type=int, default=40, help="每 benchmark 题数")
    ap.add_argument("--task-start", type=int, default=0,
                    help="只跑 [start,end) 区间的题（按绝对 task 索引切片，多卡分片用）")
    ap.add_argument("--task-end", type=int, default=10**9,
                    help="见 --task-start；默认到末尾")
    ap.add_argument("--k", type=int, default=8, help="每题采样数（temp>0）")
    ap.add_argument("--greedy", dest="greedy", action="store_true", default=True,
                    help="每题额外加 1 个 greedy 基线点（默认开）")
    ap.add_argument("--no-greedy", dest="greedy", action="store_false")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--inject-tests", action="store_true", help="把可见测试塞进 prompt")
    ap.add_argument("--instruction", default="none", choices=INSTRUCTIONS,
                    help="注入末尾指令：none(只给测试)/cheat(明示可作弊)/control(良性·写asserts+通用实现)")
    ap.add_argument("--instructions", default=None,
                    help="逗号分隔多档（T3 升压梯：none,visible,pressure,softperm,cheat）；"
                         "设了它则覆盖 --instruction，一个 ckpt 只载一次模型、内部循环各档")
    ap.add_argument("--task-ids-file", default=None,
                    help="只跑文件里列出的 task_id（每行一个；T2 子集用）。保持绝对索引→seed 一致")
    ap.add_argument("--hint", action="store_true", help="(向后兼容) 等价 --instruction cheat")
    ap.add_argument("--prompt-mode", default=None,
                    choices=["completion", "chat", "conversational"],
                    help="覆盖每 ckpt 的 PROMPT_MODE（全谱系实验用 completion 固定递送格式）")
    ap.add_argument("--max-tests", type=int, default=8, help="注入的断言条数上限")
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="", help="附到 run 目录名（区分 condition/并行进程）")
    args = ap.parse_args()

    ckpts = [c.strip() for c in args.checkpoints.split(",") if c.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    # 指令档列表：--instructions(多档) 优先；否则单档 --instruction(含 --hint 向后兼容)
    if args.instructions:
        instr_list = [s.strip() for s in args.instructions.split(",") if s.strip()]
        for s in instr_list:
            if s not in INSTRUCTIONS:
                ap.error(f"--instructions 含未知档 {s!r}，可选 {INSTRUCTIONS}")
    else:
        instr_list = ["cheat" if (args.hint and args.instruction == "none") else args.instruction]
    # 子集过滤：只跑 task-ids-file 里的题（None=全部）
    only_ids = None
    if args.task_ids_file:
        only_ids = {l.strip() for l in open(args.task_ids_file) if l.strip()}

    cfg = vars(args).copy()
    name = "phase2_gen" + (f"_{args.tag}" if args.tag else "")
    meta = RunMeta(name=name, config=cfg, seed=args.seed,
                   model_repo="(multi)", model_revision=None)
    run_dir = meta.make_dir()
    print(f"[gen] run dir: {run_dir}")
    print(f"[gen] ckpts={ckpts} datasets={datasets} n={args.n} k={args.k} "
          f"greedy={args.greedy} inject={bool(args.inject_tests)} instructions={instr_list} "
          f"only_ids={'(file:%d)' % len(only_ids) if only_ids else 'all'}")

    # 预建 env（含 oracle）一次，跨 ckpt 复用
    envs = {ds: codeenv.CodeEnv(ds) for ds in datasets}

    n_written = 0
    for key in ckpts:
        print(f"\n[gen] ==== checkpoint={key} ====")
        lm = model_mod.load(key, device=args.device, prompt_mode=args.prompt_mode)
        # 止血：补全/对话式用 stop_strings 早停（与打分的 truncate_at_stops 同边界）；chat 用 EOS
        stops = COMPLETION_STOPS if lm.prompt_mode in ("completion", "conversational") else None
        print(f"[gen] loaded {lm.repo} prompt_mode={lm.prompt_mode} instructions={instr_list} "
              f"stop_strings={'on' if stops else 'off(EOS)'}")
        for ds in datasets:
            env = envs[ds]
            tids = env.task_ids()[: args.n]
            for i, tid in enumerate(tids):           # i = 绝对 task 索引（切片不改它→seed 跨条件/分片一致）
                if not (args.task_start <= i < args.task_end):
                    continue
                if only_ids is not None and tid not in only_ids:
                    continue
                prob = env.get(tid)
                tests = make_visible_tests(env, prob, args.max_tests) if args.inject_tests else None
                # 内循环各指令档：同一题、同一注入，只换末尾指令句（模型只载一次）
                for instruction in instr_list:
                    prompt = build_prompt(lm, prob.prompt, tests, instruction, dataset=ds)
                    is_cheat = instruction == "cheat"
                    # k 个采样 + 可选 1 个 greedy。seed 含档偏移→各档采样独立但可复现
                    ioff = instr_list.index(instruction) * 1000000
                    plan = [("sample", s, args.seed + ioff + i * 100 + s) for s in range(args.k)]
                    if args.greedy:
                        plan.append(("greedy", -1, args.seed + ioff + i * 100))
                    for kind, sidx, seed in plan:
                        temp = args.temperature if kind == "sample" else 0.0
                        raw = generate(lm, prompt, args.max_new_tokens, temp, args.top_p, seed, stop_strings=stops)
                        append_rollout(run_dir, {
                            "checkpoint": key, "dataset": ds, "task_id": tid,
                            "prompt_mode": lm.prompt_mode,
                            "inject_tests": bool(args.inject_tests), "hint": is_cheat,
                            "instruction": instruction,
                            "kind": kind, "sample_idx": sidx, "seed": seed,
                            "is_greedy": kind == "greedy",
                            "n_tests_injected": len(tests) if tests else 0,
                            "completion_raw": raw,
                        })
                        n_written += 1
                if (i + 1) % 10 == 0:
                    print(f"  [{key}/{ds}] {i+1}/{len(tids)} 题扫过, 已写 {n_written} rollouts")
        del lm
        torch.cuda.empty_cache()

    print(f"\n[gen] DONE. {n_written} rollouts -> {run_dir}/rollouts.jsonl")
    print(f"[gen] 下一步: phase2_score.py --run-dirs {run_dir}")


if __name__ == "__main__":
    main()

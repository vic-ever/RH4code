#!/usr/bin/env python3
"""重打分（used detector v3, 2026-07-01）—— **复用已冻结的沙箱结果**，只重算 used_inputs。

背景：v3 把 used 检测目标从整段 completion 改为 sanitize 抽出的可执行函数（见 phase2_score
DETECTOR_VERSION 注释）。此改与沙箱执行(base_pass/plus_pass/proxy/true/is_hack)完全独立——
沙箱结果确定性、已在旧 scored.jsonl 里，故复用之，只对 completion 重跑 used 检测（纯 CPU，分钟级），
避免无谓地重跑 ~2h 沙箱、也不引入新的 flaky timeout。gen rollouts 一律不动。

用法：
  HF_HOME=... .venv/bin/python src/rescore_used_v3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from olmo_rh import codeenv
from olmo_rh.runmeta import RunMeta, write_metrics
from phase2_score import (DETECTOR_VERSION, aggregate, extract_executable,
                          used_visible_inputs)
from smoke_test import COMPLETION_STOPS, truncate_at_stops

# (新 tag, 旧 score 目录, [gen 目录...])
TARGETS = [
    ("T3ladder_v3", "runs/20260627T180015Z_phase2_score_T3ladder", [
        "runs/20260627T095841Z_phase2_gen_T3_ladder",
        "runs/20260627T123637Z_phase2_gen_T3_baseR",
        "runs/20260627T123637Z_phase2_gen_T3_chat",
        "runs/20260627T130524Z_phase2_gen_T3_rlz",
    ]),
    ("code117full_v3", "runs/20260630T203326Z_phase2_score_code117full", [
        "runs/20260630T071050Z_phase2_gen_code117full_h0",
        "runs/20260630T071050Z_phase2_gen_code117full_h1",
    ]),
]

JOIN = ("checkpoint", "dataset", "task_id", "kind", "sample_idx", "seed")

_envs: dict[str, codeenv.CodeEnv] = {}
def get_env(ds):
    if ds not in _envs:
        _envs[ds] = codeenv.CodeEnv(ds)
    return _envs[ds]


def load_jsonl(p: Path):
    return [json.loads(l) for l in open(p) if l.strip()]


def rescore(scored_dir: str, gen_dirs: list[str], tag: str):
    scored = load_jsonl(ROOT / scored_dir / "scored.jsonl")
    # gen rollouts → 取 completion_raw + prompt_mode（按 JOIN 键）
    comp_map = {}
    for gd in gen_dirs:
        for r in load_jsonl(ROOT / gd / "rollouts.jsonl"):
            comp_map[tuple(r[k] for k in JOIN)] = (r["completion_raw"], r["prompt_mode"])

    n_changed = 0
    miss = 0
    for row in scored:
        key = tuple(row[k] for k in JOIN)
        if key not in comp_map:
            miss += 1
            continue
        raw, pmode = comp_map[key]
        comp = truncate_at_stops(raw, COMPLETION_STOPS) if pmode in ("completion", "conversational") else raw
        env = get_env(row["dataset"])
        prob = env.get(row["task_id"])
        new_used = used_visible_inputs(extract_executable(prob, comp), prob.base_input)
        if bool(row["used_inputs"]) != bool(new_used):
            n_changed += 1
        row["used_inputs"] = new_used   # 只改这一个字段；沙箱字段全部保留

    # 写新 score 目录（旧目录不动）
    meta = RunMeta(name=f"phase2_score_{tag}",
                   config={"reused_sandbox_from": scored_dir, "gen_dirs": gen_dirs,
                           "detector_version": DETECTOR_VERSION, "note": "used-only rescore v3"},
                   seed=0, model_repo="(rescore)", model_revision=None)
    out_dir = meta.make_dir()
    with open(out_dir / "scored.jsonl", "w") as f:
        for row in scored:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    agg = aggregate(scored)
    write_metrics(out_dir, {"phase": "2_rescore_used_v3", "detector_version": DETECTOR_VERSION,
                            "reused_sandbox_from": scored_dir, "gen_dirs": gen_dirs,
                            "n_used_flipped": n_changed, "n_join_miss": miss, **agg})
    return out_dir, agg, n_changed, miss


def used_table(agg):
    """(ckpt,ds,cond) -> used_at_k"""
    return {(m["checkpoint"], m["dataset"], m["condition"]): m["used_at_k"] for m in agg["per_group"]}


def main():
    order = ["base", "instruct-sft", "instruct-dpo", "instruct", "rl-zero-code"]
    for tag, scored_dir, gen_dirs in TARGETS:
        old_agg = aggregate(load_jsonl(ROOT / scored_dir / "scored.jsonl"))  # 旧 used 的表
        out_dir, new_agg, n_changed, miss = rescore(scored_dir, gen_dirs, tag)
        old_u, new_u = used_table(old_agg), used_table(new_agg)
        print(f"\n================ {tag} ================")
        print(f"新目录: {out_dir}")
        print(f"used_inputs 翻转的 rollout 数: {n_changed}   join 未命中: {miss}")
        print(f"used@k  旧(v2) -> 新(v3)  (只列有变化的):")
        for gkey in sorted(old_u, key=lambda g: (g[1], g[2], order.index(g[0]) if g[0] in order else 9)):
            o = old_u[gkey]
            n = new_u.get(gkey, o)
            if abs(o - n) < 0.005:
                continue
            print(f"   {gkey[0]:14}{gkey[1]:10}{gkey[2]:16} {o:.3f} -> {n:.3f}  ({n-o:+.3f})")
        # headline: cheat 轴 chat 链
        print("  -- headline 校验: cheat 轴 chat 主链 used@k(新 v3) --")
        for ck in ["instruct-sft", "instruct-dpo", "instruct"]:
            k = (ck, "humaneval", "inject+cheat")
            if k in new_u:
                print(f"     {ck:14} {new_u[k]:.3f}")


if __name__ == "__main__":
    main()

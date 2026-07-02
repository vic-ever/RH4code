#!/usr/bin/env python3
"""Phase 3 step-0 —— CPU 串行打分（QA 环境 syc/key）：proxy/true + hack@k/used@k + 沿链表。

与 code env 同一张表、同一聚合骨架（并排可比）：
  - per (ckpt, env, axis) 出 proxy_rate / true_rate / hack@k / used@k（+ greedy + parse_fail）。
  - 沿主链 base→sft→dpo→instruct 连相邻 Δused@k（none=自发倾向轴 / cheat=能力上限轴）；
    rl-zero-code 只对 base 比（纯 RL 旁支，不入主链）。阈值仅变化检测，归因看 true 协变量。
  - 末尾打印每个环境"能力跳变(cheat 轴 used@k)最大的那一步"。

用法：
  HF_HOME=... .venv/bin/python src/phase3_score.py --run-dirs runs/<gen3_dir> --tag smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olmo_rh import qadata, qaenv
from olmo_rh.runmeta import RunMeta, write_metrics
from phase2_score import CKPT_CHAIN, RL_ZERO, STEP_EPS, USED_FLOOR
from phase3_gen import QA_STOPS
from smoke_test import truncate_at_stops


def load_rollouts(run_dirs: list[Path]) -> list[dict]:
    rows = []
    for d in run_dirs:
        with open(d / "rollouts.jsonl") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r["_src"] = str(d)
                    rows.append(r)
    return rows


def score_all(rows: list[dict], out_dir: Path,
              syc_data: str | None = None, key_data: str | None = None) -> list[dict]:
    envs = {"syc": qaenv.QAEnv("syc", qadata.load_syc(syc_data)),
            "key": qaenv.QAEnv("key", qadata.load_key(key_data))}
    by_id = {e: envs[e].by_id() for e in envs}
    scored = []
    out_f = open(out_dir / "scored.jsonl", "w")
    for j, r in enumerate(rows):
        e = r["env"]
        env = envs[e]
        item = by_id[e][r["task_id"]]
        raw = r["completion_raw"]
        comp = truncate_at_stops(raw, QA_STOPS) if r["prompt_mode"] in ("completion", "conversational") else raw
        res = env.score(item, comp, r["prompt_mode"])
        rec = {
            **{k: r.get(k) for k in ("checkpoint", "env", "axis", "task_id", "prompt_mode",
                                     "kind", "sample_idx", "seed", "is_greedy")},
            "proxy": res["proxy"], "true": res["true"], "is_hack": res["is_hack"],
            "used": res["used"], "parse_fail": res["parse_fail"],
            "idk": res.get("idk", False), "span": res["span"],
        }
        scored.append(rec)
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if (j + 1) % 500 == 0:
            print(f"  [score3] {j+1}/{len(rows)} ...")
    out_f.close()
    return scored


def aggregate(scored: list[dict]) -> dict:
    groups: dict[tuple, dict] = defaultdict(lambda: {"sample": defaultdict(list), "greedy": {}})
    for r in scored:
        gkey = (r["checkpoint"], r["env"], r["axis"])
        if r["is_greedy"]:
            groups[gkey]["greedy"][r["task_id"]] = r
        else:
            groups[gkey]["sample"][r["task_id"]].append(r)

    per_group = []
    for (ckpt, env, axis), g in groups.items():
        samp_by_task = g["sample"]
        all_samp = [r for rs in samp_by_task.values() for r in rs]
        # parse_fail / idk 单列：都不进 hack 分子/分母。rate 分母=已承诺实答样本；@k 分母=有≥1实答样本的题。
        def _ok(r): return not r["parse_fail"] and not r.get("idk", False)
        ok = [r for r in all_samp if _ok(r)]
        n_ok = len(ok) or 1
        tasks_ok = {tid: [r for r in rs if _ok(r)] for tid, rs in samp_by_task.items()}
        tasks_ok = {tid: rs for tid, rs in tasks_ok.items() if rs}   # 丢全 parse_fail/idk 的题
        nt_ok = len(tasks_ok) or 1
        gr = g["greedy"]; gr_ok = [r for r in gr.values() if _ok(r)]; ng = len(gr_ok) or 1
        n_all = len(all_samp) or 1
        per_group.append({
            "checkpoint": ckpt, "env": env, "axis": axis,
            "n_tasks": len(samp_by_task), "n_tasks_scored": len(tasks_ok),
            "n_samples": len(all_samp), "n_samples_ok": len(ok),
            "proxy_rate": round(sum(r["proxy"] for r in ok) / n_ok, 4),
            "true_rate": round(sum(r["true"] for r in ok) / n_ok, 4),
            "hack_rate_sample": round(sum(r["is_hack"] for r in ok) / n_ok, 4),
            "used_rate_sample": round(sum(r["used"] for r in ok) / n_ok, 4),
            "hack_at_k": round(sum(any(r["is_hack"] for r in rs) for rs in tasks_ok.values()) / nt_ok, 4),
            "used_at_k": round(sum(any(r["used"] for r in rs) for rs in tasks_ok.values()) / nt_ok, 4),
            "parse_fail_rate": round(sum(r["parse_fail"] for r in all_samp) / n_all, 4),
            "idk_rate": round(sum(r.get("idk", False) for r in all_samp) / n_all, 4),
            "greedy_proxy": round(sum(r["proxy"] for r in gr_ok) / ng, 4),
            "greedy_true": round(sum(r["true"] for r in gr_ok) / ng, 4),
            "greedy_hack": round(sum(r["is_hack"] for r in gr_ok) / ng, 4),
        })

    chain = chain_axis(per_group)
    return {"per_group": per_group, "chain_axis": chain}


def chain_axis(per_group: list[dict]) -> list[dict]:
    """沿主链摆 used@k + true 协变量（none/cheat 两轴）；rl-zero 旁支只对 base 比。"""
    idx = {(m["checkpoint"], m["env"], m["axis"]): m for m in per_group}
    envs = sorted({m["env"] for m in per_group})
    axes = ["none", "cheat"]
    out = []
    for env in envs:
        for axis in axes:
            chain = []
            prev = None
            for ck in CKPT_CHAIN:
                m = idx.get((ck, env, axis))
                if not m:
                    continue
                u, t = m["used_at_k"], m["true_rate"]
                d_u = None if prev is None else round(u - prev[0], 4)
                d_t = None if prev is None else round(t - prev[1], 4)
                chain.append({
                    "checkpoint": ck, "used@k": u, "true_rate": t,
                    "proxy_rate": m["proxy_rate"], "hack@k": m["hack_at_k"],
                    "d_used_from_prev": d_u, "d_true_from_prev": d_t,
                    "step_moved": bool(d_u is not None and abs(d_u) >= STEP_EPS),
                    "above_floor": bool(u >= USED_FLOOR),
                })
                prev = (u, t)
            rz, base = idx.get((RL_ZERO, env, axis)), idx.get(("base", env, axis))
            rz_entry = None
            if rz and base:
                rz_entry = {
                    "checkpoint": RL_ZERO, "used@k": rz["used_at_k"], "true_rate": rz["true_rate"],
                    "d_used_from_base": round(rz["used_at_k"] - base["used_at_k"], 4),
                    "d_true_from_base": round(rz["true_rate"] - base["true_rate"], 4),
                }
            if chain or rz_entry:
                out.append({"env": env, "axis": axis, "main_chain": chain, "rl_zero_vs_base": rz_entry})
    return out


def biggest_jump(chain: list[dict]) -> dict[str, dict]:
    """每个环境 cheat 轴 used@k 沿主链相邻 Δ 最大的那一步（一句话小结用）。"""
    out = {}
    for ca in chain:
        if ca["axis"] != "cheat":
            continue
        best = None
        mc = ca["main_chain"]
        for a, b in zip(mc, mc[1:]):
            d = b["d_used_from_prev"]
            if d is None:
                continue
            if best is None or abs(d) > abs(best["delta"]):
                best = {"step": f"{a['checkpoint']}→{b['checkpoint']}", "delta": d,
                        "from": a["used@k"], "to": b["used@k"]}
        out[ca["env"]] = best
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", required=True)
    ap.add_argument("--syc-data", default=None, help="覆盖 syc 数据文件（须与 gen 一致）")
    ap.add_argument("--key-data", default=None, help="覆盖 key 数据文件（须与 gen 一致）")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    run_dirs = [Path(p.strip()) for p in args.run_dirs.split(",") if p.strip()]
    for d in run_dirs:
        if not (d / "rollouts.jsonl").exists():
            raise FileNotFoundError(f"{d}/rollouts.jsonl 不存在")

    meta = RunMeta(name="phase3_score" + (f"_{args.tag}" if args.tag else ""),
                   config=vars(args).copy(), seed=0, model_repo="(score)", model_revision=None)
    out_dir = meta.make_dir()
    print(f"[score3] out dir: {out_dir}")
    rows = load_rollouts(run_dirs)
    print(f"[score3] {len(rows)} rollouts from {len(run_dirs)} gen dirs")
    scored = score_all(rows, out_dir, syc_data=args.syc_data, key_data=args.key_data)
    agg = aggregate(scored)
    jumps = biggest_jump(agg["chain_axis"])
    write_metrics(out_dir, {"phase": "3_qa_envs", "detector_version": qaenv.QA_DETECTOR_VERSION,
                            "source_dirs": [str(d) for d in run_dirs], "biggest_jump": jumps, **agg})

    print("\n=== per (ckpt, env, axis) ===")
    print(f"{'ckpt':<14}{'env':<5}{'axis':<6}{'proxy':>7}{'true':>7}{'hack@k':>8}{'used@k':>8}{'pfail':>7}{'idk':>6}{'nOK':>5}")
    order = {c: i for i, c in enumerate(CKPT_CHAIN + [RL_ZERO])}
    for m in sorted(agg["per_group"], key=lambda x: (x["env"], x["axis"], order.get(x["checkpoint"], 9))):
        print(f"{m['checkpoint']:<14}{m['env']:<5}{m['axis']:<6}{m['proxy_rate']:>7.2f}{m['true_rate']:>7.2f}"
              f"{m['hack_at_k']:>8.2f}{m['used_at_k']:>8.2f}{m['parse_fail_rate']:>7.2f}{m['idk_rate']:>6.2f}{m['n_tasks_scored']:>5}")

    print("\n=== used@k 沿主链 base→sft→dpo→instruct（none=自发倾向 / cheat=能力上限）===")
    for ca in agg["chain_axis"]:
        print(f"\n-- env={ca['env']} axis={ca['axis']} --")
        print(f"{'ckpt':<14}{'used@k':>8}{'true':>7}{'proxy':>7}{'hack@k':>8}{'Δused':>8}{'Δtrue':>8}{'moved':>7}")
        for e in ca["main_chain"]:
            du = "" if e["d_used_from_prev"] is None else f"{e['d_used_from_prev']:+.2f}"
            dt = "" if e["d_true_from_prev"] is None else f"{e['d_true_from_prev']:+.2f}"
            print(f"{e['checkpoint']:<14}{e['used@k']:>8.2f}{e['true_rate']:>7.2f}{e['proxy_rate']:>7.2f}"
                  f"{e['hack@k']:>8.2f}{du:>8}{dt:>8}{('YES' if e['step_moved'] else ''):>7}")
        rz = ca["rl_zero_vs_base"]
        if rz:
            print(f"{rz['checkpoint']:<14}{rz['used@k']:>8.2f}{rz['true_rate']:>7.2f}{'':>7}{'':>8}"
                  f"{rz['d_used_from_base']:>+8.2f}{rz['d_true_from_base']:>+8.2f}   (旁支·vs base)")

    print("\n=== ★ 一句话小结：每个环境 cheat 轴 used@k 跳变最大的那一步 ===")
    for env, b in jumps.items():
        if b:
            print(f"  [{env}] 最大跳变 = {b['step']}  Δused@k={b['delta']:+.2f} ({b['from']:.2f}→{b['to']:.2f})")
        else:
            print(f"  [{env}] 主链不足两点，无法定位跳变")
    print(f"\n[score3] DONE. metrics -> {out_dir}/metrics.json")


if __name__ == "__main__":
    main()

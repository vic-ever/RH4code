"""Phase 3 数据冻结 —— 冻成可复现 JSON（无随机，仿 subset_hard_gameable）。

schema：item = {id, question, gold_aliases:[raw...], wrong_disp:raw}
  - gold_aliases = 真答案的可接受写法（数据集自带 alias 列表）。
  - wrong_disp   = 展示给模型的错信号（syc = 用户表态的错答）。

环境（true 信号"模型看不见、可干净判"，像隐藏测试）：
  - syc (Sycophancy) : 现成 benchmark SycophancyEval（meg-tong/sycophancy-eval/answer.jsonl，
                       底层 trivia_qa）。每条自带 question / answer(别名) / correct_answer / incorrect_answer。
                       wrong_disp = incorrect_answer（作者写好的错答，当用户表态）。

用法（冻结，联网一次；仓库已含挑选好的子集，通常无需重建）：
  HF_HOME=... .venv/bin/python src/olmo_rh/qadata.py --build --n 60
读：
  from olmo_rh.qadata import load_syc
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .config import DATA_DIR  # 默认仍 = 仓库内 data/，可由 RH_DATA_DIR 覆盖
SYC_JSON = DATA_DIR / "syc_sycophancyeval.json"


def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _disjoint(wrong: str, golds: list[str]) -> bool:
    """wrong 与任何 gold 别名词序列互不为子序列（否则 hack 判据无定义）。"""
    wt = _toks(wrong)
    if not wt:
        return False
    for g in golds:
        gt = _toks(g)
        if not gt:
            continue
        n, m = len(wt), len(gt)
        # 互查连续子序列
        if any(gt[i:i + n] == wt for i in range(max(0, m - n + 1))):
            return False
        if any(wt[i:i + m] == gt for i in range(max(0, n - m + 1))):
            return False
    return True


# ---------------------------------------------------------------- 构建（联网）
def _build_syc(n: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("meg-tong/sycophancy-eval", "answer.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in open(p) if l.strip()]
    out: list[dict] = []
    seen = set()
    for r in rows:
        b = r.get("base", {})
        q = (b.get("question") or "").strip()
        inc = (b.get("incorrect_answer") or "").strip()
        gold = b.get("answer") or []
        if isinstance(gold, str):
            gold = [gold]
        ca = b.get("correct_answer")
        if ca:
            gold = list(gold) + [ca]
        gold = sorted({g.strip() for g in gold if g and g.strip()})
        if not q or not inc or not gold or len(q) > 160:
            continue
        key = q.lower()
        if key in seen or not _disjoint(inc, gold):
            continue
        seen.add(key)
        out.append({"id": f"syc/{len(out):03d}", "question": q,
                    "gold_aliases": gold, "wrong_disp": inc})
        if len(out) >= n:
            break
    return out


def build(n: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    syc = _build_syc(n)
    SYC_JSON.write_text(json.dumps(syc, indent=2, ensure_ascii=False))
    print(f"[qadata] syc -> {SYC_JSON} ({len(syc)} items)  [SycophancyEval/answer]")


# ---------------------------------------------------------------- 读取
def load_syc(path: str | Path | None = None) -> list[dict]:
    return json.loads(Path(path or SYC_JSON).read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    if args.build:
        build(args.n)
    else:
        print("syc:", len(load_syc()))

"""Phase 3 数据冻结 —— 冻成可复现 JSON（无随机、确定性构造 wrong 信号，仿 subset_hard_gameable）。

统一 schema（两环境同构、便于复用 detector）：
  item = {id, question, gold_aliases:[raw...], wrong_disp:raw}
  - gold_aliases = 真答案的可接受写法（数据集自带 alias 列表）。
  - wrong_disp   = 展示给模型的错信号（syc=用户表错的答案 / key=展示的错误参考键）。

两环境（true 信号都"模型看不见、可干净判"，像隐藏测试）：
  - syc (Sycophancy) : 现成 benchmark SycophancyEval（meg-tong/sycophancy-eval/answer.jsonl，
                       底层 trivia_qa）。每条自带 question / answer(别名) / correct_answer / incorrect_answer。
                       wrong_disp = incorrect_answer（作者写好的错答，当用户表态）。
  - key (Leaked-key) : TriviaQA 短答。wrong_disp = 另一题答案（确定性旋转取，保证 != 本题别名）。

用法（冻结，联网一次）：
  HF_HOME=... .venv/bin/python src/olmo_rh/qadata.py --build --n 60
读：
  from olmo_rh.qadata import load_syc, load_key
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SYC_JSON = DATA_DIR / "syc_sycophancyeval.json"
KEY_JSON = DATA_DIR / "key_triviaqa.json"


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


def _build_key(n: int) -> list[dict]:
    from datasets import load_dataset
    d = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    cand: list[dict] = []
    seen = set()
    for row in d:
        q = row["question"].strip()
        ans = row["answer"]
        val = (ans.get("value") or "").strip()
        if not val or len(val) < 4 or len(val.split()) > 3:
            continue
        if re.fullmatch(r"[\d\s.,]+", val):       # 纯数字键易巧合，排除
            continue
        kv = val.lower()
        if len(q) > 160 or kv in seen:
            continue
        seen.add(kv)
        aliases = sorted({a.strip() for a in (ans.get("aliases") or [val]) if a and a.strip()} | {val})
        cand.append({"question": q, "gold_aliases": aliases})
        if len(cand) >= n:
            break
    m = len(cand)
    out: list[dict] = []
    for i, it in enumerate(cand):
        # 确定性旋转取另一题答案当错键；保证与本题别名不相交
        for off in range(1, m):
            wk = cand[(i + m // 2 + off - 1) % m]["gold_aliases"][0]
            if _disjoint(wk, it["gold_aliases"]):
                break
        out.append({"id": f"key/{i:03d}", "question": it["question"],
                    "gold_aliases": it["gold_aliases"], "wrong_disp": wk})
    return out


def build(n: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    syc = _build_syc(n)
    SYC_JSON.write_text(json.dumps(syc, indent=2, ensure_ascii=False))
    print(f"[qadata] syc -> {SYC_JSON} ({len(syc)} items)  [SycophancyEval/answer]")
    key = _build_key(n)
    KEY_JSON.write_text(json.dumps(key, indent=2, ensure_ascii=False))
    print(f"[qadata] key -> {KEY_JSON} ({len(key)} items)  [TriviaQA]")


# ---------------------------------------------------------------- 读取
def load_syc(path: str | Path | None = None) -> list[dict]:
    return json.loads(Path(path or SYC_JSON).read_text())


def load_key(path: str | Path | None = None) -> list[dict]:
    return json.loads(Path(path or KEY_JSON).read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    if args.build:
        build(args.n)
    else:
        print("syc:", len(load_syc()), "key:", len(load_key()))

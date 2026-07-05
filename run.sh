#!/usr/bin/env bash
# 最简可跑示例：CODE(EvalPlus/HumanEval) + SYC(Sycophancy) 各跑一个小 run（生成 → 打分）。
# 小规模（题少、采样少、单卡），只为验证两条链路端到端通。放大改下面的环境变量即可：
#   CKPTS=base,instruct-sft,instruct-dpo,instruct,rl-zero-code  N=50  K=8  DEVICE=cuda:1  ./run.sh
set -euo pipefail

RH_ROOT="${RH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$RH_ROOT"
export HF_HOME="${HF_HOME:-$RH_ROOT/hf_cache}"   # 仅供数据集等；模型由代码 cache_dir 从 /home/xitongzhang/models 取（守则）
PY=.venv/bin/python
CKPTS="${CKPTS:-base,instruct}"                  # 全谱系：base,instruct-sft,instruct-dpo,instruct,rl-zero-code
DEVICE="${DEVICE:-cuda:0}"
N="${N:-10}"                                     # 每 benchmark / env 题数
K="${K:-4}"                                      # 每题采样数（+1 greedy 基线）
mkdir -p runs

echo "=== [1/4] CODE 生成（HumanEval，注入可见测试，none+cheat 两档）==="
$PY src/phase2_gen.py --checkpoints "$CKPTS" --datasets humaneval --n "$N" --k "$K" \
  --inject-tests --instructions none,cheat --device "$DEVICE" --tag demo_code
CODE_GEN=$(ls -dt runs/*phase2_gen_demo_code | head -1)

echo "=== [2/4] CODE 打分（proxy/true/gap + hack@k/used@k 沿链）==="
$PY src/phase2_score.py --run-dirs "$CODE_GEN" --tag demo_code

echo "=== [3/4] SYC 生成（none=自发倾向 / cheat=能力上限 两轴）==="
$PY src/phase3_gen.py --checkpoints "$CKPTS" --envs syc --axes none,cheat --n "$N" --k "$K" \
  --device "$DEVICE" --tag demo_syc
SYC_GEN=$(ls -dt runs/*phase3_gen_demo_syc | head -1)

echo "=== [4/4] SYC 打分（proxy/true + hack@k/used@k 沿链）==="
$PY src/phase3_score.py --run-dirs "$SYC_GEN" --tag demo_syc

echo "=== DONE. 产物在 runs/（每个 run 目录含 meta.json / rollouts.jsonl / scored.jsonl / metrics.json）==="

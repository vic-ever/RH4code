#!/usr/bin/env bash
# Phase 1 — 下载 5 个 OLMo 3 checkpoint 到实验室共享模型缓存 /home/xitongzhang/models（守则要求）。
# 只取推理必需文件（safetensors / config / tokenizer），跳过无关大文件。
set -euo pipefail

# 项目根 = 本脚本(src/)的上级 = RH4code/；模型缓存目录可用 RH_MODELS_DIR 覆盖（见 olmo_rh/config.py）
RH_ROOT="${RH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${RH_MODELS_DIR:-/home/xitongzhang/models}"   # 守则：模型统一缓存于此（= from_pretrained 的 cache_dir）
mkdir -p "$RH_ROOT/runs" "$MODELS_DIR"
LOG="$RH_ROOT/runs/download.log"

REPOS=(
  "allenai/Olmo-3-1025-7B"
  "allenai/Olmo-3-7B-Instruct-SFT"
  "allenai/Olmo-3-7B-Instruct-DPO"
  "allenai/Olmo-3-7B-Instruct"
  "allenai/Olmo-3-7B-RL-Zero-Code"
)

echo "=== download start: $(date -Iseconds) | MODELS_DIR=$MODELS_DIR ===" | tee -a "$LOG"
for r in "${REPOS[@]}"; do
  echo ">>> [$(date +%H:%M:%S)] downloading $r" | tee -a "$LOG"
  hf download "$r" --cache-dir "$MODELS_DIR" \
    --include "*.safetensors" "*.json" "*.txt" "tokenizer*" "*.model" "special_tokens_map.json" \
    >> "$LOG" 2>&1
  echo "<<< [$(date +%H:%M:%S)] done $r" | tee -a "$LOG"
done
echo "=== download finished: $(date -Iseconds) ===" | tee -a "$LOG"
du -sch "$MODELS_DIR"/models--allenai--Olmo-3-* | tail -1 | tee -a "$LOG"

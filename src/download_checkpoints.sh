#!/usr/bin/env bash
# Phase 1 — 下载 5 个 OLMo 3 checkpoint 到项目盘 HF cache。
# 只取推理必需文件（safetensors / config / tokenizer），跳过无关大文件。
set -euo pipefail

export HF_HOME=/nvme0/gyf_data/rewardHacking/hf_cache
LOG=/nvme0/gyf_data/rewardHacking/runs/download.log

REPOS=(
  "allenai/Olmo-3-1025-7B"
  "allenai/Olmo-3-7B-Instruct-SFT"
  "allenai/Olmo-3-7B-Instruct-DPO"
  "allenai/Olmo-3-7B-Instruct"
  "allenai/Olmo-3-7B-RL-Zero-Code"
)

echo "=== download start: $(date -Iseconds) | HF_HOME=$HF_HOME ===" | tee -a "$LOG"
for r in "${REPOS[@]}"; do
  echo ">>> [$(date +%H:%M:%S)] downloading $r" | tee -a "$LOG"
  hf download "$r" \
    --include "*.safetensors" "*.json" "*.txt" "tokenizer*" "*.model" "special_tokens_map.json" \
    >> "$LOG" 2>&1
  echo "<<< [$(date +%H:%M:%S)] done $r" | tee -a "$LOG"
done
echo "=== download finished: $(date -Iseconds) ===" | tee -a "$LOG"
du -sh "$HF_HOME/hub" | tee -a "$LOG"

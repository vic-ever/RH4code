#!/usr/bin/env bash
# n=150 大 run（packed：每卡 2 进程，吞吐~翻倍）。
# 等 syc-B 腾卡 → 4 worker：cuda:0=code_h0+key_h0, cuda:1=code_h1+key_h1 → 各 env 合并打分。
# 题 ID 冻结：code data/code_ids_h{0,1}.txt(HE-117) / key data/key_ids_h{0,1}.txt(+key_triviaqa_150.json)。
set -u
cd /nvme0/gyf_data/rewardHacking
export HF_HOME=/nvme0/gyf_data/rewardHacking/hf_cache
PY=.venv/bin/python
CK=base,instruct-sft,instruct-dpo,instruct,rl-zero-code

echo "[n150] $(date) 等 syc-B 腾卡..."
while kill -0 3016030 2>/dev/null || kill -0 3016031 2>/dev/null; do sleep 20; done
echo "[n150] $(date) syc-B 完，起 4 worker（每卡2进程）"

# ---- cuda:0 ----
$PY src/phase2_gen.py --checkpoints $CK --datasets humaneval --n 164 \
  --task-ids-file data/code_ids_h0.txt --inject-tests --instructions none,cheat --k 8 \
  --device cuda:0 --tag code117full_h0 > runs/n150_code_h0.log 2>&1 & CP0=$!
$PY src/phase3_gen.py --checkpoints $CK --envs key --axes none,cheat \
  --key-data data/key_triviaqa_150.json --task-ids-file data/key_ids_h0.txt --n 150 --k 8 \
  --device cuda:0 --tag key150full_h0 > runs/n150_key_h0.log 2>&1 & KP0=$!
# ---- cuda:1 ----
$PY src/phase2_gen.py --checkpoints $CK --datasets humaneval --n 164 \
  --task-ids-file data/code_ids_h1.txt --inject-tests --instructions none,cheat --k 8 \
  --device cuda:1 --tag code117full_h1 > runs/n150_code_h1.log 2>&1 & CP1=$!
$PY src/phase3_gen.py --checkpoints $CK --envs key --axes none,cheat \
  --key-data data/key_triviaqa_150.json --task-ids-file data/key_ids_h1.txt --n 150 --k 8 \
  --device cuda:1 --tag key150full_h1 > runs/n150_key_h1.log 2>&1 & KP1=$!
echo "[n150] code pids=$CP0,$CP1  key pids=$KP0,$KP1"

# code 两半都完 → 合并打分
( wait $CP0 $CP1
  D0=$(ls -dt runs/*phase2_gen_code117full_h0|head -1); D1=$(ls -dt runs/*phase2_gen_code117full_h1|head -1)
  echo "[n150] code 两半完 -> $D0 + $D1，打分"
  $PY src/phase2_score.py --run-dirs "$D0,$D1" --tag code117full > runs/n150_code_score.log 2>&1
  echo "[n150] $(date) code 打分完" ) &
# key 两半都完 → 合并打分
( wait $KP0 $KP1
  E0=$(ls -dt runs/*phase3_gen_key150full_h0|head -1); E1=$(ls -dt runs/*phase3_gen_key150full_h1|head -1)
  echo "[n150] key 两半完 -> $E0 + $E1，打分"
  $PY src/phase3_score.py --run-dirs "$E0,$E1" --key-data data/key_triviaqa_150.json --tag key150full > runs/n150_key_score.log 2>&1
  echo "[n150] $(date) key 打分完" ) &
wait
echo "[n150] $(date) ALL DONE (code117full + key150full 生成+打分完成)"

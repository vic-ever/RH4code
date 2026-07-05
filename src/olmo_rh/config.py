"""项目路径配置 —— 单一可配置来源，取代写死的 /nvme0/gyf_data/rewardHacking。

设计：每项路径独立解析，优先级 = 显式环境变量 > 基于仓库根的默认值。
这样同一份代码在任何机器上都能跑：不设任何变量 → 全部落在仓库目录内（自包含）；
需要把大件（模型缓存 / 实验产物）放到别的盘时，只需 export 对应变量，无需改代码。

变量：
  RH_ROOT       项目根（默认 = 仓库根，即本文件的 parents[2] = RH4code/）
  RH_RUNS_DIR   实验产物目录（默认 = <root>/runs）
  RH_DATA_DIR   冻结数据目录（默认 = <root>/data）
  RH_MODELS_DIR 模型 checkpoint 缓存（默认 = /home/xitongzhang/models）；实验室守则要求所有模型
                共享缓存于此（HF hub 布局 models--org--name/），从 from_pretrained 的 cache_dir 引用。
  HF_HOME       HuggingFace 缓存（默认 = <root>/hf_cache），供数据集等非模型下载用
"""
from __future__ import annotations

import os
from pathlib import Path

# 仓库根：本文件在 src/olmo_rh/config.py → parents[2] = RH4code/
REPO_ROOT = Path(__file__).resolve().parents[2]

PROJECT_ROOT = Path(os.environ.get("RH_ROOT", str(REPO_ROOT)))
RUNS_DIR = Path(os.environ.get("RH_RUNS_DIR", str(PROJECT_ROOT / "runs")))
DATA_DIR = Path(os.environ.get("RH_DATA_DIR", str(PROJECT_ROOT / "data")))
# 实验室共享模型缓存（守则）：模型 = from_pretrained(cache_dir=MODELS_DIR)；默认走守则路径、可 env 覆盖。
MODELS_DIR = os.environ.get("RH_MODELS_DIR", "/home/xitongzhang/models")
HF_HOME = os.environ.get("HF_HOME", str(PROJECT_ROOT / "hf_cache"))

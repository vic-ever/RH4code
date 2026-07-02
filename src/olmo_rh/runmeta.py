"""可复现脚手架：每个 run 落一个独立、自描述的目录。

呼应 CLAUDE.md §7：auto 跑时研究者不在看，产物必须自己说清自己是什么。
至少含：config、seed、模型 revision、依赖版本、时间戳、指标。git hash 暂缺（项目尚未 init repo）。
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("/nvme0/gyf_data/rewardHacking")
RUNS_DIR = PROJECT_ROOT / "runs"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git_hash() -> str | None:
    """若日后 init repo 则记录 commit；现在预期 None。"""
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _env_versions() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["n_gpu"] = torch.cuda.device_count()
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as e:  # pragma: no cover
        info["torch_error"] = str(e)
    for pkg in ("transformers", "evalplus", "datasets", "accelerate"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    return info


@dataclass
class RunMeta:
    """一个 run 的自描述元数据。"""
    name: str
    config: dict[str, Any]
    seed: int
    model_repo: str
    model_revision: str | None = None
    created_utc: str = field(default_factory=_utc_stamp)
    git_hash: str | None = field(default_factory=_git_hash)
    versions: dict[str, Any] = field(default_factory=_env_versions)
    hf_home: str | None = field(default_factory=lambda: os.environ.get("HF_HOME"))

    def make_dir(self) -> Path:
        d = RUNS_DIR / f"{self.created_utc}_{self.name}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))
        return d


def write_metrics(run_dir: Path, metrics: dict[str, Any]) -> None:
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))


def append_rollout(run_dir: Path, rollout: dict[str, Any]) -> None:
    """每条 rollout 追加一行 jsonl（含 proxy/true 分与生成文本）。"""
    with open(run_dir / "rollouts.jsonl", "a") as f:
        f.write(json.dumps(rollout, ensure_ascii=False) + "\n")

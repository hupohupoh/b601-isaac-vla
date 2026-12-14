"""Resolve which training round each real_v4 policy service serves.

切轮次只改 ckpt_rounds.json 里的 step；也可以临时用环境变量 B601_CKPT_STEP
覆盖，不改文件、不动 git。

单独看/切换用 set_round.py。
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path(__file__).with_name("ckpt_rounds.json")


def rounds():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def checkpoint_for(model):
    inventory = rounds()
    if model not in inventory:
        raise SystemExit(f"未登记该模型：{model}")
    entry = inventory[model]
    step = int(os.environ.get("B601_CKPT_STEP") or entry["step"])
    available = entry.get("available_steps")
    if available is not None and step not in available:
        raise SystemExit(f"{model} 没有 step {step} 的检查点，可选：{available}")
    checkpoint = ROOT / entry["run"] / "checkpoints" / f"{step:06d}" / "pretrained_model"
    if not checkpoint.is_dir():
        raise SystemExit(f"{model} 检查点不存在：{checkpoint}")
    return checkpoint

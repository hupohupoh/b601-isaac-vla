"""查看或切换 v4 策略服务使用的训练轮次。

用法：
    python3 reports/real_pi05_full/set_round.py                 # 列出当前轮次与可选轮次
    python3 reports/real_pi05_full/set_round.py pi05_v4a 3600   # 切到 step 3600

切换后需要让服务重新启动才会生效（示教台里先「停止」再「启动」，或
systemctl --user restart rebot-workbench-pi05-v4a.service）。
临时试某个轮次而不改文件：启动前设 B601_CKPT_STEP=3600。
"""
import json
import sys
from pathlib import Path

REGISTRY = Path(__file__).with_name("ckpt_rounds.json")
ROOT = Path(__file__).resolve().parents[2]


def load():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def save(data):
    REGISTRY.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def show(data):
    for model, entry in data.items():
        mark = [s for s in entry["available_steps"] if s == entry["step"]]
        current = f"step {entry['step']}" + (f"（eval_loss {entry['eval_loss']}）" if mark else "（该 step 不在清单内）")
        print(f"{model}  {entry['label']}")
        print(f"  当前：{current}")
        print(f"  可选：{entry['available_steps']}")
        print(f"  说明：{entry['note']}")


def main():
    data = load()
    if len(sys.argv) == 1:
        show(data)
        return
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    model, step = sys.argv[1], sys.argv[2]
    if model not in data:
        raise SystemExit(f"未登记该模型：{model}")
    if not step.isdigit():
        raise SystemExit(f"step 必须是整数：{step}")
    step = int(step)
    entry = data[model]
    if step not in entry["available_steps"]:
        raise SystemExit(f"{model} 没有 step {step} 的检查点，可选：{entry['available_steps']}")
    checkpoint = ROOT / entry["run"] / "checkpoints" / f"{step:06d}" / "pretrained_model"
    if not checkpoint.is_dir():
        raise SystemExit(f"检查点不存在：{checkpoint}")
    entry["step"] = step
    entry["eval_loss"] = None
    entry["note"] = entry["note"] + f"（已手动切到 step {step}）"
    save(data)
    print(f"{model} 已切到 step {step}：{checkpoint}")
    print("重启该模型服务后生效。")


if __name__ == "__main__":
    main()

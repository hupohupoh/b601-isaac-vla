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


def eval_of(entry, step):
    """当前 step 的 eval_loss，查 step_eval；旧格式回落到顶层 eval_loss。"""
    table = entry.get("step_eval") or {}
    if str(step) in table:
        return table[str(step)]
    if entry.get("step") == step:
        return entry.get("eval_loss")
    return None


def fmt(value):
    return "未记录" if value is None else f"{value:.4f}"


def show(data):
    for model, entry in data.items():
        table = entry.get("step_eval") or {}
        current = entry["step"]
        best = min(table.items(), key=lambda kv: kv[1]) if table else None
        print(f"{model}  {entry['label']}")
        print(f"  当前：step {current}（eval_loss {fmt(eval_of(entry, current))}）")
        if best:
            flag = "  ← 已存检查点中最低" if int(best[0]) == current else ""
            print(f"  最低：step {best[0]}（eval_loss {best[1]:.4f}）{flag}")
        print(f"  可选：{entry['available_steps']}")
        if table:
            detail = ", ".join(f"{s}:{table[str(s)]:.4f}" for s in entry["available_steps"] if str(s) in table)
            print(f"  各步 eval：{detail}")
        print(f"  说明：{entry['note']}")
        print()


def main():
    data = load()
    if len(sys.argv) == 1:
        show(data)
        return
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    model, step = sys.argv[1], sys.argv[2]
    if model not in data:
        raise SystemExit(f"未登记该模型：{model}，可选：{list(data)}")
    if not step.isdigit():
        raise SystemExit(f"step 必须是整数：{step}")
    step = int(step)
    entry = data[model]
    if step not in entry["available_steps"]:
        raise SystemExit(f"{model} 没有 step {step} 的检查点，可选：{entry['available_steps']}")
    checkpoint = ROOT / entry["run"] / "checkpoints" / f"{step:06d}" / "pretrained_model"
    if not checkpoint.is_dir():
        raise SystemExit(f"检查点不存在：{checkpoint}")

    previous = entry["step"]
    entry["step"] = step
    entry["eval_loss"] = eval_of(entry, step)
    save(data)

    print(f"{model} 已切到 step {step}（eval_loss {fmt(entry['eval_loss'])}），原为 step {previous}。")
    print(f"  路径：{checkpoint}")
    print("  重启该模型服务后生效。")
    table = entry.get("step_eval") or {}
    if table:
        best_step, best_value = min(table.items(), key=lambda kv: kv[1])
        if int(best_step) != step:
            print(f"  注意：已存检查点中最低是 step {best_step}（eval_loss {best_value:.4f}）。")


if __name__ == "__main__":
    main()

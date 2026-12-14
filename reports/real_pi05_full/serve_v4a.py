"""Launch `pi05_v4a` — real_v4 实验A（1:1:1 配比）的 Action-Expert。

具体用哪个 step 由 ckpt_rounds.json 决定，当前默认为全局 eval_loss 最低的 step 3400。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from ckpt_rounds import checkpoint_for  # noqa: E402
from serve_pi05_action_expert import serve  # noqa: E402

MODEL = "pi05_v4a"

if __name__ == "__main__":
    serve(checkpoint_for(MODEL), port=18070, model_name=MODEL)

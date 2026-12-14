"""Launch `pi05_v4b` — real_v4 实验B（原始配比）的 Action-Expert。

具体用哪个 step 由 ckpt_rounds.json 决定，当前默认为已存检查点里 eval_loss 最低的 step 2000。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from ckpt_rounds import checkpoint_for  # noqa: E402
from serve_pi05_action_expert import serve  # noqa: E402

MODEL = "pi05_v4b"

if __name__ == "__main__":
    serve(checkpoint_for(MODEL), port=18071, model_name=MODEL)

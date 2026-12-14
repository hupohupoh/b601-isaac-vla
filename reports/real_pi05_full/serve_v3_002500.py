"""Launch `pi05_v3_002500` (b601_real_v3 Action-Expert step 2500, eval_loss=0.0433)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from serve_pi05_action_expert import serve  # noqa: E402

if __name__ == "__main__":
    serve(
        "outputs/train/pi05_b601_real_full_action_expert_1gpu_train_20261207T164200Z/checkpoints/002500/pretrained_model",
        port=18069,
        model_name="pi05_v3_002500",
    )

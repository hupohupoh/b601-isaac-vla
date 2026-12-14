"""Launch `pi05_v3_001500` (b601_real_v3 Action-Expert step 1500, eval_loss=0.0423)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from serve_pi05_action_expert import serve  # noqa: E402

if __name__ == "__main__":
    serve(
        "outputs/train/pi05_b601_real_full_action_expert_1gpu_train_20261207T164200Z/checkpoints/001500/pretrained_model",
        port=18068,
        model_name="pi05_v3_001500",
    )

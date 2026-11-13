"""Source-preserving 30 Hz motor-angle dataset transformations.

No function here enables motors or assumes different robots share a zero pose.
"""
from __future__ import annotations

import math
import numpy as np


def ceil_div(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def grid_positions(source_start: int, length: int, source_fps: int,
                   target_fps: int = 30) -> tuple[np.ndarray, int]:
    """Global-grid sampling positions in fractional episode-local source frames."""
    if min(length, source_fps, target_fps) <= 0 or source_start < 0:
        raise ValueError("Invalid source interval or FPS")
    first = ceil_div(source_start * target_fps, source_fps)
    end = ceil_div((source_start + length) * target_fps, source_fps)
    positions = np.arange(first, end, dtype=np.float64) * source_fps / target_fps - source_start
    return positions, first


def previous_indices(positions: np.ndarray, length: int) -> np.ndarray:
    return np.clip(np.floor(np.asarray(positions) + 1e-9).astype(np.int64), 0, length - 1)


def sample_values(values: np.ndarray, positions: np.ndarray, *, linear: bool) -> np.ndarray:
    values = np.asarray(values)
    left = previous_indices(positions, len(values))
    if not linear:
        return values[left].copy()
    right = np.minimum(left + 1, len(values) - 1)
    alpha = np.clip(np.asarray(positions) - left, 0., 1.)[:, None]
    return values[left] * (1 - alpha) + values[right] * alpha


def motor_radians(values: np.ndarray, unit: str) -> np.ndarray:
    if unit not in {"degrees", "radians"}:
        raise ValueError(f"Unconfirmed motor angle unit: {unit}")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite motor angle")
    return values * (math.pi / 180 if unit == "degrees" else 1.)


def map_gripper(states, actions, *, action_scale=1, already_mapped=False):
    """User-approved sign convention; only unscaled action inputs get scale six."""
    if already_mapped:
        raise ValueError("Refusing to apply the gripper mapping twice")
    if action_scale not in (1, 6):
        raise ValueError("Only explicitly approved source scales 1 or 6 are supported")
    states, actions = (np.array(x, dtype=np.float64, copy=True) for x in (states, actions))
    if states.shape != actions.shape or states.ndim != 2 or states.shape[1] != 7:
        raise ValueError("Expected equal N-by-7 state/action arrays")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite state/action")
    states[:, -1] = -np.abs(states[:, -1])
    actions[:, -1] = -np.abs(actions[:, -1]) * action_scale
    return states, actions


def map_arm_actions(actions, reverse_axes, *, already_mapped=False):
    """Reverse explicitly approved one-based motor action axes, preserving state."""
    if already_mapped:
        raise ValueError("Refusing to apply the arm action mapping twice")
    axes = list(reverse_axes)
    if any(type(axis) is not int or not 1 <= axis <= 6 for axis in axes) or len(set(axes)) != len(axes):
        raise ValueError("Expected distinct one-based arm axes from 1 through 6")
    result = np.array(actions, dtype=np.float64, copy=True)
    if result.ndim != 2 or result.shape[1] != 7 or not np.isfinite(result).all():
        raise ValueError("Expected finite N-by-7 actions")
    result[:, [axis - 1 for axis in axes]] *= -1
    return result


def check_frame_sequence(indices: np.ndarray) -> None:
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError("Missing, duplicate or nonzero-start episode frame indices")


def check_measured_angle_jumps(states, source_fps, *, allow_native_jumps=False):
    """Never interpolate unexplained jumps; optionally retain native 30Hz records."""
    if np.max(np.abs(np.diff(states, axis=0)), initial=0) > math.pi:
        if not (source_fps == 30 and allow_native_jumps):
            raise ValueError("Unexplained measured-angle jump > pi; no auto-unwrapping")


def rename_camera_keys(row: dict, cameras: dict[str, str]) -> dict:
    result = {}
    for key, value in row.items():
        for original, target in cameras.items():
            old = "observation.images." + original
            new = "observation.images." + target
            if key == old or key.startswith(old + "/") or ("/" + old + "/") in key:
                key = key.replace(old, new)
                break
        if key in result:
            raise ValueError("Camera mapping is not one-to-one")
        result[key] = value
    return result


def feature_stats(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    return {"min": x.min(axis=0).tolist(), "max": x.max(axis=0).tolist(),
            "mean": x.mean(axis=0).tolist(), "std": x.std(axis=0).tolist(),
            "count": [len(x)],
            **{f"q{q:02d}": np.quantile(x, q / 100, axis=0).tolist()
               for q in [1, 10, 50, 90, 99]}}


def video_filter(source_start_frame: int, source_fps: int, target_fps: int = 30) -> str:
    """Quantize source timestamps upward so output always holds the preceding image."""
    return (f"setpts=PTS-STARTPTS+{source_start_frame}/({source_fps}*TB),"
            f"fps=fps={target_fps}:round=up:eof_action=pass,setpts=PTS-STARTPTS")

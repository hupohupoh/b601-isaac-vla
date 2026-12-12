"""Trim the fast zero-to-tray transit prefix from zero-start episodes into a clean episode store."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from b601_vla.real_episodes import discover_real_episodes, validate_real_episode  # noqa: E402


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def trim_episodes(
    src_root: Path,
    dst_root: Path,
    *,
    zero_norm_threshold: float = 0.25,
    ready_norm_threshold: float = 1.9,
    overwrite: bool = False,
) -> dict:
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source episodes directory not found: {src_root}")
    if dst_root.resolve() == src_root.resolve():
        raise ValueError("Refusing to overwrite source directory in place")
    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"Destination exists (pass --overwrite): {dst_root}")
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    trimmed = []
    unchanged = 0
    for ep_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        meta_path = ep_dir / "meta.json"
        frames_path = ep_dir / "frames.jsonl"
        if not meta_path.is_file() or not frames_path.is_file():
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames = [json.loads(line) for line in frames_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        s6 = np.array([f["state"][:6] for f in frames], dtype=float)
        norm0 = float(np.linalg.norm(s6[0]))

        t_cut = 0
        if norm0 < zero_norm_threshold:
            hits = np.where(np.linalg.norm(s6, axis=1) >= ready_norm_threshold)[0]
            if len(hits) == 0:
                raise ValueError(f"{ep_dir.name}: never reached norm >= {ready_norm_threshold}")
            t_cut = int(hits[0])
            if len(frames) - t_cut < 30:
                raise ValueError(f"{ep_dir.name}: too few frames remain after trim ({len(frames) - t_cut})")

        out_ep = dst_root / ep_dir.name
        out_ep.mkdir(parents=True, exist_ok=True)

        if t_cut == 0:
            unchanged += 1
            for src_file in ep_dir.rglob("*"):
                if src_file.is_file():
                    _link_or_copy(src_file, out_ep / src_file.relative_to(ep_dir))
            continue

        fps = float(meta.get("fps", 30))
        kept = frames[t_cut:]
        t0_grid = float(kept[0]["timestamp"])
        base_src_ts = float(kept[0].get("source_timestamp", t0_grid))
        new_lines = []
        for idx, row in enumerate(kept):
            updated = dict(row)
            updated["timestamp"] = round(idx / fps, 6)
            if row.get("source_timestamp") is not None:
                updated["source_timestamp"] = round(float(row["source_timestamp"]) - base_src_ts, 6)
            if isinstance(row.get("camera_timestamps"), dict):
                updated["camera_timestamps"] = {
                    k: (round(float(v) - t0_grid, 6) if v is not None else None)
                    for k, v in row["camera_timestamps"].items()
                }
            if row.get("joint_timestamp") is not None:
                updated["joint_timestamp"] = round(float(row["joint_timestamp"]) - t0_grid, 6)
            images = row.get("images") or {}
            for _cam_key, rel_path in images.items():
                src_img = ep_dir / rel_path
                dst_img = out_ep / rel_path
                if not dst_img.exists():
                    _link_or_copy(src_img, dst_img)
            new_lines.append(json.dumps(updated, ensure_ascii=False))

        (out_ep / "frames.jsonl").write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        new_meta = dict(meta)
        new_meta["frame_count"] = len(kept)
        new_meta["duration"] = round((len(kept) - 1) / fps, 6) if len(kept) > 1 else 0.0
        if isinstance(meta.get("keyframes"), list):
            new_kf = []
            for kf in meta["keyframes"]:
                if isinstance(kf, dict) and isinstance(kf.get("frame_index"), int) and kf["frame_index"] >= t_cut:
                    new_kf.append(
                        {
                            **kf,
                            "frame_index": kf["frame_index"] - t_cut,
                            "timestamp": round((kf["frame_index"] - t_cut) / fps, 6),
                        }
                    )
            new_meta["keyframes"] = new_kf
        new_meta["trimmed_zero_start"] = {
            "original_frame_count": len(frames),
            "t_cut": t_cut,
            "norm0_before": round(norm0, 4),
            "norm0_after": round(float(np.linalg.norm(s6[t_cut])), 4),
            "gripper_at_cut": round(float(kept[0]["state"][6]), 4),
        }
        (out_ep / "meta.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        check = validate_real_episode(out_ep, allow_simulation=False, expected_fps=30, verify_all_images=True)
        if not check["valid"]:
            raise ValueError(f"Trimmed episode {ep_dir.name} invalid: {check['errors']}")
        trimmed.append(
            {
                "id": ep_dir.name,
                "original_len": len(frames),
                "t_cut": t_cut,
                "new_len": len(kept),
                "norm0_before": round(norm0, 3),
                "norm0_after": round(float(np.linalg.norm(s6[t_cut])), 3),
                "gripper_at_cut": round(float(kept[0]["state"][6]), 3),
            }
        )

    valid, invalid = discover_real_episodes(dst_root, allow_simulation=False, expected_fps=30, verify_all_images=False)
    if invalid:
        raise ValueError(f"Trimmed validation failed: {len(invalid)} invalid episodes (first: {invalid[0]})")

    # Verify all resulting start norms are outside zero-start regime.
    min_norm_after = math.inf
    for ep in valid:
        first_line = next(line for line in (ep["path"] / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        s0 = json.loads(first_line)["state"][:6]
        min_norm_after = min(min_norm_after, float(np.linalg.norm(s0)))

    return {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "total_valid_episodes": len(valid),
        "trimmed_count": len(trimmed),
        "unchanged_count": unchanged,
        "min_start_norm_after": round(min_norm_after, 4),
        "total_labeled_frames": sum(ep["labeled_frame_count"] for ep in valid),
        "trimmed_episodes": trimmed,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src-root", type=Path, default=Path(r"F:\rebot_segmented_work\episodes"))
    p.add_argument("--dst-root", type=Path, default=Path(r"F:\rebot_segmented_work\episodes_v2"))
    p.add_argument("--zero-norm-threshold", type=float, default=0.25)
    p.add_argument("--ready-norm-threshold", type=float, default=1.9)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--report-json", type=Path, default=Path(r"F:\rebot_segmented_work\trim_v2_report.json"))
    args = p.parse_args(argv)
    summary = trim_episodes(
        args.src_root,
        args.dst_root,
        zero_norm_threshold=args.zero_norm_threshold,
        ready_norm_threshold=args.ready_norm_threshold,
        overwrite=args.overwrite,
    )
    if args.report_json:
        args.report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

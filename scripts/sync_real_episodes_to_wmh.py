"""Repeatable local-to-wmh sync, validation, upload, and remote release build helper."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from b601_vla.real_episodes import discover_real_episodes, plan_real_split  # noqa: E402

REMOTE_HOST = "wmh"
REMOTE_ROOT = "/data/user/wangminghang/sirui_pj/b601_isaac_vla"

SYNC_FILES = [
    "src/b601_vla/real_episodes.py",
    "scripts/convert_real_episodes_to_release.py",
    "scripts/train_b601_real_pi05_lora.py",
    "scripts/train_b601_real_pi05_full.py",
    "scripts/train_b601_real_smolvla.py",
    "scripts/sync_real_episodes_to_wmh.py",
    "sh/b601_real_pi05_lora.sh",
    "sh/b601_real_pi05_full.sh",
    "sh/b601_real_smolvla.sh",
    "tests/test_real_episodes.py",
    "portable_release_assets/training/release_dataset.py",
    "portable_release_assets/training/check_release.py",
]


def _sha256_file(path: Path, *, max_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    remaining = max_bytes
    with path.open("rb") as stream:
        while remaining is None or remaining > 0:
            to_read = 8 * 1024 * 1024 if remaining is None else min(8 * 1024 * 1024, remaining)
            chunk = stream.read(to_read)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def _ssh(host: str, script: str, *, dry_run: bool = False, stream: bool = False) -> str:
    cmd = ["ssh", "-o", "BatchMode=yes", host, "bash -s"]
    if dry_run:
        print("[DRY-RUN] ssh:", script.strip())
        return ""
    payload = script.replace("\r\n", "\n").encode("utf-8")
    if stream:
        subprocess.run(cmd, input=payload, check=True)
        return ""
    try:
        res = subprocess.run(cmd, input=payload, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout.decode("utf-8", errors="replace"), end="")
        if exc.stderr:
            print(exc.stderr.decode("utf-8", errors="replace"), end="", file=sys.stderr)
        raise
    out = res.stdout.decode("utf-8", errors="replace")
    if out:
        print(out, end="")
    return out


def _scp(local_path: Path, host: str, remote_path: str, *, dry_run: bool = False) -> None:
    cmd = ["scp", "-q", "-o", "BatchMode=yes", str(local_path), f"{host}:{remote_path}"]
    if dry_run:
        print("[DRY-RUN]", " ".join(cmd))
        return
    subprocess.run(cmd, check=True)


def _remote_file_state(host: str, remote_path: str) -> tuple[int, str | None]:
    out = _ssh(
        host,
        f"""
if [ -f '{remote_path}' ]; then
  sz=$(stat -c %s '{remote_path}')
  if [ "$sz" -gt 0 ]; then
    sha=$(sha256sum '{remote_path}' | awk '{{print $1}}')
  else
    sha=""
  fi
  echo "$sz $sha"
else
  echo "0 "
fi
""",
    ).strip()
    parts = out.split()
    size = int(parts[0]) if parts else 0
    sha = parts[1] if len(parts) > 1 and parts[1] else None
    return size, sha


def _sftp_batch(host: str, batch_commands: str) -> None:
    cmd = ["sftp", "-o", "BatchMode=yes", "-b", "-", host]
    payload = batch_commands.replace("\r\n", "\n").encode("utf-8")
    subprocess.run(cmd, input=payload, check=True)


def _upload_resumable(
    local_path: Path,
    host: str,
    remote_path: str,
    *,
    expected_sha256: str,
    max_attempts: int = 5,
    dry_run: bool = False,
) -> None:
    if dry_run:
        print(f"[DRY-RUN] Resumable upload {local_path} -> {host}:{remote_path}")
        return

    local_size = local_path.stat().st_size
    local_dir_posix = local_path.parent.resolve().as_posix()
    local_name = local_path.name

    for attempt in range(1, max_attempts + 1):
        remote_size, remote_sha = _remote_file_state(host, remote_path)
        if remote_size == local_size and remote_sha == expected_sha256:
            print(f"[upload] Remote file already complete and SHA256-verified ({local_size} bytes).", flush=True)
            return

        can_resume = False
        if 0 < remote_size < local_size and remote_sha is not None:
            local_prefix_sha = _sha256_file(local_path, max_bytes=remote_size)
            if local_prefix_sha == remote_sha:
                can_resume = True
                print(
                    f"[upload] Attempt {attempt}/{max_attempts}: resuming from {remote_size}/{local_size} bytes "
                    f"(prefix SHA256 {remote_sha[:12]}... matched).",
                    flush=True,
                )
            else:
                print(
                    f"[upload] Remote prefix mismatch at {remote_size} bytes ({remote_sha} != {local_prefix_sha}); restarting.",
                    flush=True,
                )
        elif remote_size > local_size or (remote_size == local_size and remote_sha != expected_sha256):
            print(f"[upload] Remote size/hash mismatch ({remote_size} vs {local_size}); restarting.", flush=True)

        if not can_resume and remote_size > 0:
            _ssh(host, f"rm -f '{remote_path}'")

        verb = "reput" if can_resume else "put"
        batch = f'lcd "{local_dir_posix}"\n{verb} "{local_name}" "{remote_path}"\n'
        try:
            _sftp_batch(host, batch)
        except subprocess.CalledProcessError as exc:
            print(f"[upload] sftp {verb} interrupted on attempt {attempt}/{max_attempts}: {exc}", flush=True)
            if attempt == max_attempts:
                raise
            continue

        final_size, final_sha = _remote_file_state(host, remote_path)
        if final_size == local_size and final_sha == expected_sha256:
            print(f"[upload] Completed and SHA256-verified ({local_size} bytes).", flush=True)
            return
        if attempt == max_attempts:
            raise RuntimeError(
                f"Remote upload verification failed after {max_attempts} attempts: "
                f"size={final_size}/{local_size}, sha={final_sha}/{expected_sha256}"
            )


def sync_code(host: str, remote_root: str, *, dry_run: bool = False) -> list[str]:
    synced = []
    for rel in SYNC_FILES:
        src = PROJECT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing local sync file: {src}")
        synced.append(rel)
    if dry_run:
        _ssh(
            host,
            f"mkdir -p {remote_root}/src/b601_vla {remote_root}/scripts {remote_root}/sh {remote_root}/tests {remote_root}/portable_release_assets/training",
            dry_run=True,
        )
        print(f"[DRY-RUN] Would upload {len(synced)} synced files via single tar archive to {host}:{remote_root}")
        return synced

    with tempfile.TemporaryDirectory() as tmp:
        code_tar = Path(tmp) / "sync_code.tar"
        with tarfile.open(code_tar, "w") as tar:
            for rel in synced:
                tar.add(PROJECT / rel, arcname=rel)
        remote_tar = f"{remote_root}/.sync_code_tmp.tar"
        _ssh(
            host,
            f"mkdir -p {remote_root}/src/b601_vla {remote_root}/scripts {remote_root}/sh {remote_root}/tests {remote_root}/portable_release_assets/training",
        )
        _scp(code_tar, host, remote_tar)
        _ssh(
            host,
            f"tar -xf '{remote_tar}' -C '{remote_root}' && rm -f '{remote_tar}' && "
            f"sed -i 's/\\r$//' {remote_root}/sh/b601_real_pi05_lora.sh {remote_root}/sh/b601_real_pi05_full.sh {remote_root}/sh/b601_real_smolvla.sh && "
            f"chmod +x {remote_root}/sh/b601_real_pi05_lora.sh {remote_root}/sh/b601_real_pi05_full.sh {remote_root}/sh/b601_real_smolvla.sh",
        )
    return synced


def pack_episodes(episodes_root: Path, valid_eps: list[dict], archive_path: Path) -> str:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w") as tar:
        for ep in valid_eps:
            ep_dir = ep["path"]
            tar.add(ep_dir, arcname=f"episodes/{ep_dir.name}")
    return _sha256_file(archive_path)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes-root", type=Path, default=Path(r"F:\rebot_segmented_work\episodes"))
    p.add_argument("--host", default=REMOTE_HOST)
    p.add_argument("--remote-root", default=REMOTE_ROOT)
    p.add_argument("--dataset-name", default="b601_real_v1")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--video-width", type=int, default=0, help="Target MP4 width (0 for native 1280)")
    p.add_argument("--video-height", type=int, default=0, help="Target MP4 height (0 for native 720)")
    p.add_argument("--code-only", action="store_true", help="Only sync code/scripts to remote host")
    p.add_argument("--archive-path", type=Path, default=None, help="Optional persistent local tar staging path")
    p.add_argument("--reuse-archive", action="store_true", help="Reuse --archive-path if it already exists")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    synced = sync_code(args.host, args.remote_root, dry_run=args.dry_run)
    if args.code_only:
        print(json.dumps({"status": "code_synced", "files": synced, "dry_run": args.dry_run}, indent=2))
        return 0

    valid, invalid = discover_real_episodes(args.episodes_root, allow_simulation=False, expected_fps=30)
    if invalid:
        raise ValueError(f"{len(invalid)} invalid episodes in {args.episodes_root}: {invalid[0]}")
    split = plan_real_split(valid, val_fraction=args.val_fraction)
    print(
        json.dumps(
            {
                "validated_episodes": len(valid),
                "train_episodes": len(split["train_episode_indices"]),
                "val_episodes": len(split["val_episode_indices"]),
                "total_labeled_frames": sum(ep["labeled_frame_count"] for ep in valid),
            },
            indent=2,
        ),
        flush=True,
    )

    if args.dry_run:
        print("[DRY-RUN] Would tar, upload, verify SHA256, convert on remote, and run check-only.")
        return 0

    def _run_with_tar(tar_path: Path) -> None:
        if args.reuse_archive and tar_path.is_file() and tar_path.stat().st_size > 0:
            digest = _sha256_file(tar_path)
        else:
            digest = pack_episodes(args.episodes_root, valid, tar_path)
        print(
            json.dumps(
                {
                    "tar_path": str(tar_path),
                    "tar_bytes": tar_path.stat().st_size,
                    "tar_sha256": digest,
                },
                indent=2,
            ),
            flush=True,
        )
        remote_raw = f"{args.remote_root}/datasets/raw/{args.dataset_name}"
        remote_tar = f"{args.remote_root}/datasets/archives/{args.dataset_name}_raw.tar"
        _ssh(args.host, f"mkdir -p {args.remote_root}/datasets/archives {remote_raw}")
        _upload_resumable(tar_path, args.host, remote_tar, expected_sha256=digest)
        remote_script = f"""
set -euo pipefail
echo "{digest}  {remote_tar}" | sha256sum -c -
rm -rf "{remote_raw}/episodes"
tar -xf "{remote_tar}" -C "{remote_raw}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"{args.remote_root}/environments/pi05-lora-py312/bin/python" "{args.remote_root}/scripts/convert_real_episodes_to_release.py" \\
  --episodes-root "{remote_raw}/episodes" \\
  --output "{args.remote_root}/datasets/{args.dataset_name}" \\
  --source-name "{args.dataset_name}" \\
  --val-fraction {args.val_fraction} \\
  --video-width {args.video_width} --video-height {args.video_height} \\
  --overwrite --verify-reader
B601_REAL_RELEASE="{args.remote_root}/datasets/{args.dataset_name}" bash "{args.remote_root}/sh/b601_real_pi05_lora.sh" check
B601_REAL_RELEASE="{args.remote_root}/datasets/{args.dataset_name}" bash "{args.remote_root}/sh/b601_real_smolvla.sh" check
"""
        _ssh(args.host, remote_script, stream=True)

    if args.archive_path is not None:
        _run_with_tar(args.archive_path)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _run_with_tar(Path(tmp) / f"{args.dataset_name}_raw.tar")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

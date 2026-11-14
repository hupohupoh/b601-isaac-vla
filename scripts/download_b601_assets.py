"""Download and verify official Seeed B601-DM MJCF, URDF, and mesh assets."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request

REPO = "Seeed-Projects/reBot-DevArm"
BRANCH = "main"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}"
API_TREE = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"

DEST_DIR = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/assets/b601_dm")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def download_with_retry(url, target_path, retries=5):
    import time
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "B601-Asset-Downloader"})
            with urllib.request.urlopen(req, timeout=20) as resp, open(target_path, "wb") as f:
                while chunk := resp.read(65536):
                    f.write(chunk)
            return
        except Exception as e:
            if attempt < retries:
                time.sleep(1.0 * attempt)
            else:
                raise e


def main():
    DEST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download source.json
    source_json_url = f"{RAW_BASE}/Rebot_Arm_description/source.json"
    source_json_path = DEST_DIR / "source.json"
    print(f"Fetching source.json from {source_json_url}...")
    urllib.request.urlretrieve(source_json_url, source_json_path)

    with open(source_json_path, "r", encoding="utf-8") as f:
        source_meta = json.load(f)

    expected_hashes = {
        item["path"]: item["sha256"]
        for item in source_meta.get("files", [])
        if item["path"].startswith("DM/")
    }
    print(f"source.json records {len(expected_hashes)} DM files with known SHA256.")

    # 2. Get repository tree
    print(f"Fetching tree from {API_TREE}...")
    req = urllib.request.Request(API_TREE, headers={"User-Agent": "B601-Asset-Downloader"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        tree_data = json.loads(resp.read().decode())

    dm_blobs = [
        item for item in tree_data.get("tree", [])
        if item["type"] == "blob" and item["path"].startswith("Rebot_Arm_description/DM/")
    ]
    print(f"Found {len(dm_blobs)} files in Rebot_Arm_description/DM/")

    success = 0
    verified = 0
    mismatches = []

    for blob in dm_blobs:
        rel_repo_path = blob["path"]  # Rebot_Arm_description/DM/...
        # Local relative path inside assets/b601_dm
        sub_path = rel_repo_path[len("Rebot_Arm_description/DM/"):]
        target_path = DEST_DIR / sub_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        url = f"{RAW_BASE}/{rel_repo_path}"

        # Check if already exists and matches hash
        key_in_meta = f"DM/{sub_path}"
        exp_sha = expected_hashes.get(key_in_meta)

        if target_path.exists() and target_path.stat().st_size > 0:
            if exp_sha:
                curr_sha = sha256_file(target_path)
                if curr_sha == exp_sha:
                    verified += 1
                    continue

        print(f"Downloading {sub_path} ({blob.get('size', 0)} bytes)...", flush=True)
        download_with_retry(url, target_path)
        success += 1

        if exp_sha:
            curr_sha = sha256_file(target_path)
            if curr_sha == exp_sha:
                verified += 1
            else:
                mismatches.append((sub_path, exp_sha, curr_sha))

    print("\n--- Summary ---")
    print(f"Total DM files: {len(dm_blobs)}")
    print(f"Verified against source.json: {verified}/{len(expected_hashes)}")
    if mismatches:
        print(f"Hash mismatches: {len(mismatches)}")
        for p, exp, got in mismatches:
            print(f"  {p}: expected {exp[:8]}... got {got[:8]}...")
    else:
        print("All tracked files passed SHA-256 verification!")

    # Write report
    report = {
        "status": "success" if not mismatches else "mismatch",
        "total_files": len(dm_blobs),
        "verified_hashes": verified,
        "expected_hashes": len(expected_hashes),
        "mismatches": mismatches
    }
    report_path = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/reports/b601_dm_assets_download.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()

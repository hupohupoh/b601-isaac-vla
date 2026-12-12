"""Verify the uploaded archive, safely extract once, and verify every package file."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import time

EXPECTED_SHA = "49e21b90c8e7521fd8b72be777491c584d12b532bbe4006416bac7fc1db18a19"
EXPECTED_SIZE = 10940784640


def digest(path):
    result=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b""):result.update(chunk)
    return result.hexdigest()


def verify(project,archive):
    started=time.monotonic();project=project.resolve();archive=archive.resolve()
    if archive.stat().st_size != EXPECTED_SIZE or digest(archive) != EXPECTED_SHA:
        raise ValueError("Uploaded archive is incomplete or has a different checksum")
    datasets=project/"datasets";datasets.mkdir(exist_ok=True)
    final=datasets/"b601_dataset_v1"
    extracted=False;members_count=None
    if not final.exists():
        stage=Path(tempfile.mkdtemp(prefix=".extract-b601-v1-",dir=datasets))
        with tarfile.open(archive,"r") as package:
            members=package.getmembers();members_count=len(members)
            for member in members:
                relative=PurePosixPath(member.name)
                if (relative.is_absolute() or ".." in relative.parts
                        or not relative.parts or relative.parts[0]!="b601_dataset_v1"
                        or not member.isfile()):
                    raise ValueError("Unexpected path or non-regular file in release")
            package.extractall(stage,filter="data")
        (stage/"b601_dataset_v1").rename(final)
        stage.rmdir();extracted=True
    checks=json.loads((final/"SHA256SUMS.json").read_text(encoding="utf-8"))
    for name,expected in checks.items():
        path=(final/name).resolve()
        if not path.is_relative_to(final) or path.stat().st_size!=expected["size"] or digest(path)!=expected["sha256"]:
            raise ValueError(f"Package file failed integrity check: {name}")
    info=json.loads((final/"dataset/meta/info.json").read_text(encoding="utf-8"))
    assert (info["total_frames"],info["total_episodes"],info["total_tasks"],info["fps"])==(749606,631,27,30)
    result={"status":"passed","archive_sha256":EXPECTED_SHA,"archive_bytes":EXPECTED_SIZE,
        "archive_members":members_count,"package_files_sha256_verified":len(checks),
        "release_root":str(final),"newly_extracted":extracted,"frames":749606,"episodes":631,
        "tasks":27,"fps":30,"gpu_used":False,"training_started":False,
        "elapsed_s":round(time.monotonic()-started,3)}
    report=project/"reports/dataset_v1_server_integrity.json";report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,required=True);p.add_argument("--archive",type=Path,required=True)
    args=p.parse_args();verify(args.project,args.archive)

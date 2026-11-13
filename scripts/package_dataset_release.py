"""Create and read back a single portable tar file with per-file SHA256 checks."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tarfile

from process_datasets_30hz import read_json, write_json
from validate_datasets_30hz import sha256


def package(release, destination):
    if not read_json(release/"checks/validation.json")["validated"]:
        raise ValueError("Full validation must pass before packaging")
    if destination.exists():raise FileExistsError(destination)
    files=sorted(p for p in release.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".cache" not in p.parts)
    manifest={p.relative_to(release).as_posix():{"size":p.stat().st_size,"sha256":sha256(p)} for p in files if p.name!="SHA256SUMS.json"}
    write_json(release/"SHA256SUMS.json",manifest)
    files=sorted(p for p in release.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".cache" not in p.parts)
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage=destination.with_name(destination.name+".partial")
    if stage.exists():raise FileExistsError(stage)
    with tarfile.open(stage,"w",format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            relative=path.relative_to(release)
            if path.is_symlink():raise ValueError("No links allowed in the portable release")
            archive.add(path,arcname=(Path(release.name)/relative).as_posix(),recursive=False)
    verified=0
    with tarfile.open(stage,"r") as archive:
        members=[m for m in archive.getmembers() if m.isfile()]
        assert len(members)==len(files)
        for member in members:
            relative=Path(member.name).relative_to(release.name).as_posix()
            assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
            stream=archive.extractfile(member);h=hashlib.sha256()
            for chunk in iter(lambda:stream.read(4*1024**2),b""):h.update(chunk)
            expected=sha256(release/relative) if relative=="SHA256SUMS.json" else manifest[relative]["sha256"]
            assert h.hexdigest()==expected,relative
            verified+=1
    stage.rename(destination)
    digest=sha256(destination)
    destination.with_suffix(destination.suffix+".sha256").write_bytes(f"{digest}  {destination.name}\n".encode("ascii"))
    result={"archive":destination.name,"bytes":destination.stat().st_size,"sha256":digest,"files_verified_inside_archive":verified,"format":"PAX tar; videos/parquet already compressed; no Windows environment or raw duplicates"}
    write_json(destination.parent/"package_report.json",result)
    print("PACKAGE_VERIFIED",result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--release",type=Path,required=True);p.add_argument("--destination",type=Path,required=True)
    a=p.parse_args();package(a.release,a.destination)

#!/usr/bin/env python3
"""Package a RedPyre release binary and verify archive completeness."""

from __future__ import annotations

import argparse
import hashlib
import stat
import tarfile
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--format", choices=("tar.gz", "zip"), required=True)
    args = parser.parse_args()

    binary = args.binary
    if not binary.is_file():
        raise SystemExit(f"missing binary: {binary}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    extras = [
        p
        for p in (Path("README.md"), Path("LICENSE"), Path("CREDITS.md"))
        if p.is_file()
    ]

    if args.format == "tar.gz":
        archive = args.outdir / f"{args.name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(binary, arcname=f"{args.name}/{binary.name}")
            for extra in extras:
                tar.add(extra, arcname=f"{args.name}/{extra.name}")
        with tarfile.open(archive, "r:gz") as tar:
            names = set(tar.getnames())
        required = {
            f"{args.name}/{binary.name}",
            f"{args.name}/README.md",
            f"{args.name}/LICENSE",
            f"{args.name}/CREDITS.md",
        }
    else:
        archive = args.outdir / f"{args.name}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(binary, arcname=f"{args.name}/{binary.name}")
            for extra in extras:
                zf.write(extra, arcname=f"{args.name}/{extra.name}")
        with zipfile.ZipFile(archive, "r") as zf:
            names = set(zf.namelist())
        required = {
            f"{args.name}/{binary.name}",
            f"{args.name}/README.md",
            f"{args.name}/LICENSE",
            f"{args.name}/CREDITS.md",
        }

    missing = sorted(required - names)
    if missing:
        raise SystemExit(f"archive {archive} missing {missing}")

    mode = archive.stat().st_mode
    archive.chmod(mode | stat.S_IRUSR)

    print(f"wrote {archive}")
    print(f"{sha256_file(archive)}  {archive.name}")


if __name__ == "__main__":
    main()

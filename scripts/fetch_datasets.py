#!/usr/bin/env python3
"""Stdlib-only fetcher and SHA-256 verifier for public photogrammetry datasets."""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

USER_AGENT = "theia-dataset-fetcher/1.0"
REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "datasets" / "manifest.json"
CHECKSUMS_NAME = "sha256sums.json"


def default_cache_dir() -> Path:
    env = os.environ.get("THEIA_DATASET_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "theia-datasets"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"  GET {url} -> {dest}")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 18)
    tmp.replace(dest)


def safe_extract_zip(archive: Path, out_dir: Path) -> None:
    root = out_dir.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            target = (root / member.filename).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                raise ValueError(f"Unsafe zip path: {member.filename}")
        zf.extractall(root)


def safe_extract_tar(archive: Path, out_dir: Path) -> None:
    root = out_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (root / member.name).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                raise ValueError(f"Unsafe tar path: {member.name}")
        tf.extractall(root)


def fetch_entry(entry: dict, target_dir: Path, checksums: dict[str, str], verify: bool) -> None:
    ds_id = entry["id"]
    print(f"[{ds_id}] tier={entry['tier']} ({entry['category']})")
    ds_dir = target_dir if entry["tier"] == 1 else target_dir / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    for item in entry["urls"]:
        dest = ds_dir / item["filename"]
        if not dest.exists():
            download_file(item["url"], dest)
        else:
            print(f"  CACHED {dest} ({dest.stat().st_size} bytes)")

        rel_key = str(dest.relative_to(target_dir))
        digest = sha256_file(dest)
        if verify and rel_key in checksums and checksums[rel_key] != digest:
            raise SystemExit(
                f"SHA-256 mismatch for {rel_key}: expected {checksums[rel_key]}, got {digest}"
            )
        checksums[rel_key] = digest

        decomp = item.get("decompress")
        if decomp == "bz2":
            out_path = ds_dir / item["output"]
            if not out_path.exists():
                print(f"  DECOMPRESS bz2 -> {out_path}")
                with bz2.open(dest, "rb") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 18)

        extract = item.get("extract")
        marker = ds_dir / f".extracted_{dest.name}"
        if extract and not marker.exists():
            print(f"  EXTRACT {extract} -> {ds_dir}")
            if extract == "zip":
                safe_extract_zip(dest, ds_dir)
            elif extract == "tar":
                safe_extract_tar(dest, ds_dir)
            marker.write_text("ok\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        choices=("1", "2", "all"),
        default="2",
        help="Dataset tier to fetch (default: 2)",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Fetch specific dataset id(s) (overrides default_tier2 filter)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Target cache directory (default: $THEIA_DATASET_DIR or ~/.cache/theia-datasets)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify recorded SHA-256 checksums (or record them on first download)",
    )
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest["datasets"]
    if args.datasets:
        wanted = set(args.datasets)
        selected = [e for e in entries if e["id"] in wanted]
        missing = wanted - {e["id"] for e in selected}
        if missing:
            print(f"Unknown dataset id(s): {sorted(missing)}", file=sys.stderr)
            return 2
    else:
        selected = []
        for e in entries:
            if args.tier == "all":
                if e.get("default_tier2", True):
                    selected.append(e)
            elif str(e["tier"]) == args.tier:
                if args.tier == "2" and not e.get("default_tier2", True):
                    continue
                selected.append(e)

    target_dir = args.dir.expanduser() if args.dir else default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    checksum_path = target_dir / CHECKSUMS_NAME
    checksums: dict[str, str] = {}
    if checksum_path.exists():
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))

    for entry in selected:
        fetch_entry(entry, target_dir, checksums, verify=args.verify)

    checksum_path.write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Done. Checksums saved to {checksum_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

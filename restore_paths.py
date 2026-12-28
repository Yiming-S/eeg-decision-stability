"""Verify the original programs and optionally copy them into their dated folders."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
PROGRAMS = ROOT / "programs"
MANIFEST_SHA256 = "6dbf60cb6eb0223e5b214cd0c349df9f4748b94126f5f271daeff14c971c3345"


def folder_map():
    folders = {}
    with (PROGRAMS / "paths.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["original_folder", "public_folder"]:
            raise ValueError("Expected original_folder,public_folder in programs/paths.csv")
        for original, public in reader:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+", original):
                raise ValueError(f"Invalid original folder: {original}")
            if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", public):
                raise ValueError(f"Invalid public folder: {public}")
            if original in folders or public in folders.values():
                raise ValueError(f"Duplicate mapping: {original} -> {public}")
            folders[original] = public
    return folders


def source_bytes(relative):
    source = PROGRAMS / relative
    if source.resolve() != source:
        raise ValueError(f"Expected a regular path without symbolic links: {source}")
    return source.read_bytes()


def verified_files():
    """Check all scripts before creating a destination. Never copy local results."""
    manifest = (ROOT / "checksums.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("checksums.csv differs from the original record")
    rows = list(csv.DictReader(manifest.decode("utf-8").splitlines()))
    folders = folder_map()
    if set(folders) != {row["folder"] for row in rows}:
        raise ValueError("The folders in programs/paths.csv and checksums.csv differ")

    files = {}
    for row in rows:
        name, original = row["file"], row["folder"]
        if not name.endswith(".py"):
            continue  # The other entries describe protocols supplied separately.
        source = Path(folders[original]) / name
        data = source_bytes(source)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {source}")
        files[Path(original) / name] = data
        if name == "overlap.py":
            # The Table S36 note travels with this script but is not in the manifest.
            files[Path(original) / "README.md"] = source_bytes(source.with_name("README.md"))
    count = sum(path.suffix == ".py" for path in files)
    print(f"Verified {count} scripts in {len(folders)} folders against checksums.csv.")
    return files


def restore(files, destination):
    if destination.is_symlink() or destination.exists():
        raise ValueError(f"Choose a new directory. Path already exists: {destination}")
    # Finish the copy and read it back before making the destination visible.
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "programs"
        for relative, data in files.items():
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if target.read_bytes() != data:
                raise OSError(f"Copy verification failed for {relative}")
        staged.rename(destination)
    print(f"Restored the dated folders and Table S36 note in {destination}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify without copying")
    mode.add_argument("destination", nargs="?", type=Path,
                      help="new directory for the original folders (parent must exist)")
    args = parser.parse_args()
    files = verified_files()
    if not args.check:
        restore(files, args.destination.expanduser())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        sys.exit(f"Path verification or restoration failed: {exc}")

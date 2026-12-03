"""Check the committed release manifest without fitting or network access."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-tracked", action="store_true",
                        help="also check that the manifest covers the Git index (requires a checkout)")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "release_manifest.json").read_text())
    errors = []
    if args.check_tracked:
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        paths = {os.fsdecode(name) for name in tracked.split(b"\0") if name}
        paths.discard("release_manifest.json")
        recorded = set(manifest["files"])
        errors.extend(f"Unlisted tracked file: {name}" for name in sorted(paths - recorded))
        errors.extend(f"Manifest entry outside the index: {name}" for name in sorted(recorded - paths))
    for name, expected in manifest["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            errors.append(f"Missing or invalid path: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Changed file: {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(json.dumps({"release": manifest["release"], "checked_files": len(manifest["files"]), "status": "verified"}))


if __name__ == "__main__":
    main()

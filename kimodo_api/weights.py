"""Download or verify the fixed, licensed files separately from the service."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from . import MODEL

ASSETS = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf8"))


def weights_path():
    return Path(os.getenv("WEIGHTS_DIR", "weights")).expanduser().resolve()


def present(path, info):
    try:
        return path.is_file() and path.stat().st_size == info["bytes"]
    except OSError:
        return False


def availability(root):
    flags = {
        directory: all(present(root / directory / name, info) for name, info in asset["files"].items())
        for directory, asset in ASSETS.items()
    }
    return {
        "weights_present": flags.pop(MODEL),
        "text_encoder_files_present": all(flags.values()),
    }


def verify(path, info):
    if not present(path, info):
        raise ValueError(f"Missing file or wrong size: {path.name}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def prepare(root: Path, *, download=False, report=None):
    for directory, asset in ASSETS.items():
        destination = root / directory
        for filename, info in asset["files"].items():
            path = destination / filename
            if download and not path.exists():
                if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
                    raise ValueError(f"Refusing to write outside the weight directory: {filename}")
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=asset["repo"], revision=asset["revision"],
                    filename=filename, local_dir=destination,
                )
            verify(path, info)
            if report:
                report(f"Verified  {directory}/{filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=weights_path())
    parser.add_argument("--verify", action="store_true", help="Only check SHA-256, no network access.")
    args = parser.parse_args()
    try:
        prepare(args.root, download=not args.verify, report=print)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Weight check failed: {exc}\n")
    except Exception as exc:
        parser.exit(1, f"Download failed ({type(exc).__name__}). Check HF access, license and disk space.\n")


if __name__ == "__main__":
    main()

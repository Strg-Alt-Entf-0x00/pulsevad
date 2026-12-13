#!/usr/bin/env python3
"""Download and verify the pinned official PulseVAD Python model artifacts."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.1.3"
SOURCE_COMMIT = "af25e79d66830a3fee74541812721f6158fc92b5"
SOURCE_ROOT = (
    "https://raw.githubusercontent.com/AydinAdnan/PulseVAD/"
    f"{SOURCE_COMMIT}/"
)
FILES = (
    (
        "pulsevad/data/pulsevad_2.1k.pth",
        "pulsevad_2.1k.pth",
        "37f3ff5db87e6e2f2beec9a31e05e7b0d7b7b48030d7c93365d094e661a6f4b6",
    ),
    (
        "pulsevad/data/mel_filterbank.npy",
        "mel_filterbank.npy",
        "6db831a2412a81992e6a67e2aa4a0a256722decd1ee09cb39bd933de8cbd34ab",
    ),
)


class DownloadError(Exception):
    """Expected download or integrity error."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(remote_path: str) -> bytes:
    url = SOURCE_ROOT + remote_path
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "pulsevad-cpp-model-fetch/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except (OSError, urllib.error.URLError) as error:
        raise DownloadError(f"Could not download {url}: {error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py",
        help="Root directory for model files (default: project model storage)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List files without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace files whose verified hashes differ",
    )
    args = parser.parse_args(argv)

    root = args.output_root.resolve()
    print(f"PulseVAD: {VERSION}")
    print(f"Source commit: {SOURCE_COMMIT}")

    for remote_path, destination_name, expected_hash in FILES:
        if args.list:
            print(f"py: {destination_name}")
            continue

        data = download(remote_path)
        if sha256(data) != expected_hash:
            raise DownloadError(f"SHA-256 mismatch for {remote_path}")

        destination = root / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            existing_hash = sha256(destination.read_bytes())
            if existing_hash == expected_hash:
                print(f"Verified, unchanged: {destination}")
                continue
            if not args.force:
                raise DownloadError(
                    f"Refusing to overwrite modified file {destination}; "
                    "pass --force to replace it"
                )

        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            output.write(data)
            temporary = Path(output.name)
        os.replace(temporary, destination)
        print(f"Downloaded: {destination}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DownloadError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

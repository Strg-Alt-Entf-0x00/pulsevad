#!/usr/bin/env python3
"""Download and verify the pinned official PulseVAD Python model artifacts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from urllib.parse import urlparse


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
CATALOG_PATH = SCRIPT_DIR / "catalog.json"
CONFIG_EXAMPLE_PATH = SCRIPT_DIR / "config.example.json"
CONFIG_PATH = PROJECT_ROOT / ".data" / SCRIPT_DIR.name / "config.json"
MAX_WHEEL_BYTES = 16 * 1024 * 1024


class DownloadError(Exception):
    """Expected download, configuration, or integrity error."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DownloadError(f"Cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise DownloadError(f"Expected a JSON object in {path}")
    return value


def _models_root(override: Path | None) -> Path:
    if override is not None:
        value = override
    else:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not CONFIG_PATH.exists():
            shutil.copyfile(CONFIG_EXAMPLE_PATH, CONFIG_PATH)
            print(f"Created local downloader config: {CONFIG_PATH}")
        config = _read_json(CONFIG_PATH)
        if config.get("schema_version") != 1:
            raise DownloadError("Downloader config schema_version must be 1")
        root_value = config.get("models_root")
        if not isinstance(root_value, str) or not root_value.strip():
            raise DownloadError("Downloader config models_root must be a non-empty path")
        value = Path(os.path.expandvars(root_value)).expanduser()

    if not value.is_absolute():
        value = PROJECT_ROOT / value
    return value.resolve()


def _download_wheel(catalog: dict) -> bytes:
    package = catalog["package"]
    version = catalog["version"]
    expected_wheel = catalog["wheel"]
    try:
        request = urllib.request.Request(
            f"https://pypi.org/pypi/{package}/{version}/json",
            headers={"User-Agent": "pulsevad-cpp-model-fetch/1.0"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            release = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        raise DownloadError(f"Could not retrieve official PyPI release metadata: {error}") from error

    matches = [
        item for item in release.get("urls", [])
        if item.get("filename") == expected_wheel["filename"]
    ]
    if len(matches) != 1:
        raise DownloadError("Pinned wheel was not uniquely present in official PyPI metadata")
    wheel_info = matches[0]
    if wheel_info.get("digests", {}).get("sha256") != expected_wheel["sha256"]:
        raise DownloadError("PyPI wheel SHA-256 does not match the pinned catalog")
    url = wheel_info.get("url", "")
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname != "files.pythonhosted.org":
        raise DownloadError("PyPI returned a wheel URL outside files.pythonhosted.org")
    if wheel_info.get("size", 0) > MAX_WHEEL_BYTES:
        raise DownloadError("Pinned model wheel exceeds the configured size limit")

    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "pulsevad-cpp-model-fetch/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            wheel = response.read(MAX_WHEEL_BYTES + 1)
    except (OSError, urllib.error.URLError) as error:
        raise DownloadError(f"Could not download the official model wheel: {error}") from error
    if len(wheel) > MAX_WHEEL_BYTES:
        raise DownloadError("Downloaded model wheel exceeds the configured size limit")
    if _sha256(wheel) != expected_wheel["sha256"]:
        raise DownloadError("Downloaded wheel SHA-256 does not match the pinned catalog")
    return wheel


def _extract_verified_files(wheel: bytes, entries: list[dict]) -> list[tuple[str, bytes]]:
    try:
        with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
            names = archive.namelist()
            outputs = []
            for entry in entries:
                member = entry["path"]
                if names.count(member) != 1:
                    raise DownloadError(f"Wheel member is missing or duplicated: {member}")
                data = archive.read(member)
                if _sha256(data) != entry["sha256"]:
                    raise DownloadError(f"SHA-256 mismatch for wheel member {member}")
                outputs.append((entry["destination"], data))
            return outputs
    except zipfile.BadZipFile as error:
        raise DownloadError(f"Downloaded artifact is not a valid wheel: {error}") from error


def _safe_destination(root: Path, relative_path: str) -> Path:
    relative = PurePosixPath(relative_path)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in ("", ".", "..") for part in relative.parts)
        or "\\" in relative_path
    ):
        raise DownloadError(f"Unsafe destination path in catalog: {relative_path!r}")
    destination = root.joinpath(*relative.parts)
    if not destination.resolve().is_relative_to(root):
        raise DownloadError(f"Destination escapes the configured model directory: {relative_path}")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, help="Override the local model output directory")
    parser.add_argument("--force", action="store_true", help="Replace files whose verified hashes differ")
    args = parser.parse_args(argv)

    catalog = _read_json(CATALOG_PATH)
    if catalog.get("schema_version") != 1:
        raise DownloadError("Catalog schema_version must be 1")
    root = _models_root(args.models_root)
    entries = catalog.get("files")
    if not isinstance(entries, list) or not entries:
        raise DownloadError("Catalog files must be a non-empty array")

    wheel = _download_wheel(catalog)
    outputs = _extract_verified_files(wheel, entries)
    root.mkdir(parents=True, exist_ok=True)

    staged: list[tuple[Path, Path]] = []
    try:
        for relative_path, data in outputs:
            destination = _safe_destination(root, relative_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                existing_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
                if existing_hash == _sha256(data):
                    print(f"Verified, unchanged: {destination}")
                    continue
                if not args.force:
                    raise DownloadError(
                        f"Refusing to overwrite modified file {destination}; pass --force to replace it"
                    )
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp",
                delete=False,
            ) as output:
                output.write(data)
                staged.append((Path(output.name), destination))

        for temporary, destination in staged:
            os.replace(temporary, destination)
            print(f"Installed: {destination}")
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DownloadError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

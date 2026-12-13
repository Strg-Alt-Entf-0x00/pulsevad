#!/usr/bin/env python3
"""Convert the upstream PulseVAD 2.1k checkpoint to the standalone C++ header."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


LAYERS = (
    ("adapter", "adapter.weight", "adapter.bias", (12, 64, 1)),
    ("conv0_dw", "conv0_dw.weight", None, (12, 1, 11)),
    ("conv0_pw", "conv0_pw.weight", "conv0_pw.bias", (8, 12, 1)),
    ("block1", "block1.weight", "block1.bias", (8, 8, 1)),
    ("block2", "block2.weight", "block2.bias", (8, 8, 1)),
    ("sub_a_dw", "subA_dw.weight", None, (8, 1, 17)),
    ("sub_a_pw", "subA_pw.weight", "subA_pw.bias", (8, 8, 1)),
    ("sub_c_dw", "subC_dw.weight", None, (8, 1, 17)),
    ("sub_c_pw", "subC_pw.weight", "subC_pw.bias", (8, 8, 1)),
    ("skip", "skip.weight", "skip.bias", (8, 8, 1)),
    ("conv4_dw", "conv4_dw.weight", None, (8, 1, 29)),
    ("conv4_pw", "conv4_pw.weight", "conv4_pw.bias", (8, 8, 1)),
    ("conv5", "conv5.weight", "conv5.bias", (8, 8, 1)),
    ("classifier", "classifier.weight", "classifier.bias", (2, 8)),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cpp_float(value: float) -> str:
    literal = f"{float(value):.9g}"
    if "." not in literal and "e" not in literal.lower():
        literal += ".0"
    return f"{literal}F"


def array_declaration(name: str, values: np.ndarray) -> str:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    if not np.isfinite(flat).all():
        raise ValueError(f"{name} contains non-finite values")
    lines = [f"inline constexpr std::array<float, {flat.size}> {name}{{{{"]
    for start in range(0, flat.size, 6):
        items = ", ".join(cpp_float(item) for item in flat[start : start + 6])
        lines.append(f"    {items},")
    lines.append("}};")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "pulsevad_2.1k.pth",
    )
    parser.add_argument(
        "--mel-filterbank",
        type=Path,
        default=PROJECT_ROOT / ".models" / "py" / "mel_filterbank.npy",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "src" / "model_data.hpp",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if not args.mel_filterbank.is_file():
        parser.error(f"Mel filterbank not found: {args.mel_filterbank}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("params") != 2118:
        raise ValueError("Expected the official PulseVAD 2.1k checkpoint (2118 parameters)")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a state_dict")

    layers: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for name, weight_key, bias_key, expected_shape in LAYERS:
        if weight_key not in state_dict:
            raise ValueError(f"Missing checkpoint tensor: {weight_key}")
        weights = state_dict[weight_key].detach().cpu().numpy().astype(np.float32)
        if tuple(weights.shape) != expected_shape:
            raise ValueError(
                f"{weight_key} has shape {tuple(weights.shape)}, expected {expected_shape}"
            )
        biases = None
        if bias_key is not None:
            if bias_key not in state_dict:
                raise ValueError(f"Missing checkpoint tensor: {bias_key}")
            biases = state_dict[bias_key].detach().cpu().numpy().astype(np.float32)
            if biases.shape != (expected_shape[0],):
                raise ValueError(
                    f"{bias_key} has shape {biases.shape}, expected {(expected_shape[0],)}"
                )
        layers.append((name, weights, biases))

    filterbank = np.load(args.mel_filterbank, allow_pickle=False)
    if filterbank.shape != (257, 64) or not np.isfinite(filterbank).all():
        raise ValueError("Expected a finite (257, 64) upstream Mel filterbank")
    if (filterbank < 0).any():
        raise ValueError("Mel filterbank weights must be non-negative")

    mel_weights: list[float] = []
    mel_bins: list[tuple[int, int, int]] = []
    for mel_index in range(64):
        indices = np.flatnonzero(filterbank[:, mel_index])
        if indices.size == 0:
            mel_bins.append((0, 0, len(mel_weights)))
            continue
        start = int(indices[0])
        end = int(indices[-1]) + 1
        values = filterbank[start:end, mel_index].astype(np.float32)
        if np.any(values == 0):
            raise ValueError(f"Mel filter {mel_index} is not contiguous")
        mel_bins.append((start, len(values), len(mel_weights)))
        mel_weights.extend(float(value) for value in values)

    if len(mel_weights) != 500:
        raise ValueError(f"Expected 500 sparse Mel weights, got {len(mel_weights)}")

    output = [
        "// Generated by tools-py/pulsevad_models_converter/pulsevad_convert_models.py; do not edit.",
        "// PulseVAD upstream model package 0.1.3, MIT license.",
        f"// Checkpoint SHA-256: {sha256(args.checkpoint)}",
        f"// Mel filterbank SHA-256: {sha256(args.mel_filterbank)}",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace pulsevad::detail::model {",
        "struct MelBin { std::uint16_t start; std::uint16_t count; std::uint16_t offset; };",
        "",
        array_declaration("mel_weights", np.asarray(mel_weights, dtype=np.float32)),
        "",
        "inline constexpr std::array<MelBin, 64> mel_bins{{",
    ]
    output.extend(f"    MelBin{{{start}, {count}, {offset}}}," for start, count, offset in mel_bins)
    output.extend(["}};", ""])
    for name, weights, biases in layers:
        output.append(array_declaration(f"{name}_weights", weights))
        if biases is not None:
            output.append("")
            output.append(array_declaration(f"{name}_bias", biases))
        output.append("")
    output.append("}  // namespace pulsevad::detail::model")
    output.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(output), encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")
    print(f"Checkpoint SHA-256: {sha256(args.checkpoint)}")
    print(f"Mel filterbank SHA-256: {sha256(args.mel_filterbank)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

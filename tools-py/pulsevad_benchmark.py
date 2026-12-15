#!/usr/bin/env python3
"""Compare the native and official Python PulseVAD implementations on AVA-Speech."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import soundfile as sf
import torch
from huggingface_hub import __version__ as huggingface_hub_version
from huggingface_hub import snapshot_download
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "nccratliri/vad-human-ava-speech"
DATASET_REVISION = "fefdf18c196e4b3de0c2cf84652e3983efb8530d"
WINDOW_SAMPLES = 3200
SAMPLE_RATE = 16000
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE
THRESHOLDS = (0.3, 0.5, 0.7)


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_dataset(split: str) -> Path:
    allow_patterns = (
        ("test/*.wav", "test/*.json")
        if split == "test"
        else ("train/*.wav", "train/*.json", "test/*.wav", "test/*.json")
    )
    path = snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
        allow_patterns=allow_patterns,
        local_dir=PROJECT_ROOT / ".data" / f"ava-speech-{split}",
    )
    return Path(path)


def get_cpp_executable(argument: str | None) -> Path:
    if argument:
        executable = Path(argument).resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"C++ benchmark executable not found: {executable}")
        return executable

    if os.name == "nt":
        build_script = PROJECT_ROOT / "build.ps1"
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(build_script),
                "-Configuration",
                "Release",
                "-Target",
                "pulsevad-corpus-bench",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        build_root = PROJECT_ROOT / ".builds" / "CPU" / "Release"
    else:
        build_root = PROJECT_ROOT / ".builds" / "corpus-benchmark"
        subprocess.run(
            [
                "cmake",
                "-S",
                str(PROJECT_ROOT),
                "-B",
                str(build_root),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                "-DPULSEVAD_BUILD_EXAMPLES=OFF",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build_root), "--config", "Release",
             "--target", "pulsevad-corpus-bench", "--parallel"],
            check=True,
        )

    candidates = sorted(build_root.rglob("pulsevad-corpus-bench*"))
    candidates = [
        path for path in candidates
        if path.is_file() and path.suffix.lower() in (".exe", "")
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one built pulsevad-corpus-bench executable, found {len(candidates)}"
        )
    return candidates[0]


def load_reference_model():
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        import pulsevad
    except ImportError as error:
        raise RuntimeError(
            "Install the official Python reference first: "
            "python -m pip install 'pulsevad==0.1.3'"
        ) from error
    if pulsevad.__version__ != "0.1.3":
        raise RuntimeError(
            f"Expected official PulseVAD 0.1.3, found {pulsevad.__version__}"
        )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = pulsevad.load_pulsevad(
        onnx=False, quantized=False, model_type="2.1k", device="cpu"
    )
    model.eval()
    return pulsevad, model


def window_speech_overlap(segments, start, end, first_segment):
    overlap = 0
    overlap_until = start
    current_segment = first_segment
    while (
        current_segment < len(segments)
        and segments[current_segment][0] < end
    ):
        segment_start, segment_end = segments[current_segment]
        overlap_start = max(start, segment_start, overlap_until)
        overlap_end = min(end, segment_end)
        overlap += max(0, overlap_end - overlap_start)
        overlap_until = max(overlap_until, segment_end)
        current_segment += 1
    return overlap


def load_audio_and_labels(dataset_root: Path, split: str):
    if split == "test":
        wav_paths = sorted((dataset_root / "test").glob("*.wav"))
    else:
        wav_paths = sorted(
            list((dataset_root / "train").glob("*.wav"))
            + list((dataset_root / "test").glob("*.wav"))
        )
    if not wav_paths:
        raise RuntimeError(f"No AVA-Speech {split} WAV files found under {dataset_root}")

    rows = []
    audio_paths = {}
    source_segments = 0
    total_samples = 0
    files_by_split = {"train": 0, "test": 0}
    windows_by_split = {"train": 0, "test": 0}
    for wav_path in wav_paths:
        label_path = wav_path.with_suffix(".json")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing annotation file for {wav_path.name}")
        audio_info = sf.info(wav_path)
        if (
            audio_info.samplerate != SAMPLE_RATE
            or audio_info.channels != 1
            or audio_info.subtype != "PCM_16"
        ):
            raise ValueError(
                f"Expected 16 kHz mono PCM16 audio in {wav_path.name}; got "
                f"{audio_info.samplerate} Hz, {audio_info.channels} channel(s), "
                f"{audio_info.subtype}"
            )
        annotation = json.loads(label_path.read_text(encoding="utf-8"))
        if annotation.get("sr") != SAMPLE_RATE:
            raise ValueError(f"Unexpected annotation sample rate in {label_path.name}")
        starts = annotation["onset"]
        ends = annotation["offset"]
        if len(starts) != len(ends) or len(starts) != len(annotation["cluster"]):
            raise ValueError(f"Mismatched annotation arrays in {label_path.name}")
        if any(cluster != "human_SPEECH" for cluster in annotation["cluster"]):
            raise ValueError(f"Unexpected AVA label in {label_path.name}")

        windows = audio_info.frames // WINDOW_SAMPLES
        if windows == 0:
            raise ValueError(f"Audio contains no complete 200 ms windows: {wav_path.name}")
        time_segments = sorted(
            (float(start), float(end)) for start, end in zip(starts, ends)
        )
        audio_duration = audio_info.frames / SAMPLE_RATE
        if any(
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end < start
            or end > audio_duration + 0.01
            for start, end in time_segments
        ):
            raise ValueError(f"Invalid speech interval in {label_path.name}")
        segments = sorted(
            (round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
            for start, end in time_segments
        )
        boundaries = sorted(value for segment in segments for value in segment)
        labels = []
        boundary_mask = []
        segment_index = 0
        boundary_index = 0
        for index in range(windows):
            start = index * WINDOW_SAMPLES
            end = start + WINDOW_SAMPLES
            while segment_index < len(segments) and segments[segment_index][1] <= start:
                segment_index += 1
            overlap = window_speech_overlap(
                segments, start, end, segment_index
            )
            labels.append(overlap >= WINDOW_SAMPLES // 2)
            center = start + WINDOW_SAMPLES // 2
            while (
                boundary_index < len(boundaries)
                and boundaries[boundary_index] < center - WINDOW_SAMPLES
            ):
                boundary_index += 1
            boundary_mask.append(
                boundary_index == len(boundaries)
                or boundaries[boundary_index] > center + WINDOW_SAMPLES
            )

        relative_name = wav_path.relative_to(dataset_root).as_posix()
        audio_paths[relative_name] = wav_path
        rows.extend(
            {
                "file": relative_name,
                "window_index": index,
                "label": labels[index],
                "boundary_interior": boundary_mask[index],
            }
            for index in range(windows)
        )
        split_name = wav_path.parent.name
        files_by_split[split_name] += 1
        windows_by_split[split_name] += windows
        source_segments += len(starts)
        total_samples += audio_info.frames

    return rows, audio_paths, {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "files": len(wav_paths),
        "files_by_split": files_by_split,
        "annotated_speech_segments": source_segments,
        "audio_duration_seconds": total_samples / SAMPLE_RATE,
        "complete_windows": len(rows),
        "windows_by_split": windows_by_split,
        "window_seconds": WINDOW_SECONDS,
        "window_label_rule": "speech overlap >= 100 ms in the 200 ms window",
        "boundary_collar_seconds": WINDOW_SECONDS,
    }


def read_native_scores(executable: Path, dataset_root: Path):
    started_at = timestamp()
    started = time.perf_counter()
    result = subprocess.run(
        [str(executable), str(dataset_root)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - started
    ended_at = timestamp()
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    scores = {
        (row["file"].replace("\\", "/"), int(row["window_index"])): float(row["score"])
        for row in rows
    }
    latencies = {
        (row["file"].replace("\\", "/"), int(row["window_index"])):
        float(row["inference_ms"])
        for row in rows
    }
    return scores, latencies, {
        "started_at": started_at,
        "finished_at": ended_at,
        "wall_seconds_including_process_startup": elapsed,
        "stderr": result.stderr.strip(),
    }


def run_python_reference(pulsevad, model, audio_paths):
    names = sorted(audio_paths)
    if not names:
        raise RuntimeError("No audio files are available for the Python reference.")

    with torch.inference_mode():
        warmup_samples = pulsevad.read_audio(audio_paths[names[0]], SAMPLE_RATE)
        warmup_count = min(20, len(warmup_samples) // WINDOW_SAMPLES)
        if warmup_count == 0:
            raise RuntimeError("The first reference WAV has no complete 200 ms window.")
        for index in range(warmup_count):
            start = index * WINDOW_SAMPLES
            pulsevad.predict_window(
                model, warmup_samples[start : start + WINDOW_SAMPLES]
            )
        del warmup_samples

        started_at = timestamp()
        started = time.perf_counter()
        scores = {}
        latencies = {}
        for name in names:
            samples = pulsevad.read_audio(audio_paths[name], SAMPLE_RATE)
            windows = len(samples) // WINDOW_SAMPLES
            for index in range(windows):
                start = index * WINDOW_SAMPLES
                window = samples[start : start + WINDOW_SAMPLES]
                call_started = time.perf_counter_ns()
                score = pulsevad.predict_window(model, window)
                call_finished = time.perf_counter_ns()
                key = (name, index)
                scores[key] = float(score)
                latencies[key] = (call_finished - call_started) / 1_000_000.0
            del samples
        elapsed = time.perf_counter() - started
        ended_at = timestamp()
    return scores, latencies, {
        "started_at": started_at,
        "finished_at": ended_at,
        "wall_seconds_including_python_loop": elapsed,
    }


def summarize_latency(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("No inference timings were recorded")

    def percentile(fraction: float) -> float:
        return ordered[min(math.ceil(fraction * len(ordered)) - 1, len(ordered) - 1)]

    mean = statistics.fmean(ordered)
    return {
        "mean_ms": mean,
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "mean_real_time_factor": WINDOW_SECONDS * 1000.0 / mean,
    }


def quality_metrics(labels, scores, mask, threshold):
    truth = np.asarray(labels, dtype=bool)[mask]
    probabilities = np.asarray(scores, dtype=np.float64)[mask]
    predictions = probabilities >= threshold
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in confusion_matrix(truth, predictions, labels=(False, True)).ravel()
    )
    return {
        "windows": int(truth.size),
        "speech_prevalence": float(np.mean(truth)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "specificity": (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive else 0.0
        ),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def write_window_details(path, rows, native_scores, python_scores):
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            (
                "file",
                "window_index",
                "start_sample",
                "start_seconds",
                "ground_truth_speech",
                "outside_boundary_collar",
                "cpp_score",
                "python_score",
                "absolute_score_error",
                "cpp_speech_at_0.50",
                "python_speech_at_0.50",
            )
        )
        for row in rows:
            key = (row["file"], row["window_index"])
            native = native_scores[key]
            reference = python_scores[key]
            writer.writerow(
                (
                    row["file"],
                    row["window_index"],
                    row["window_index"] * WINDOW_SAMPLES,
                    row["window_index"] * WINDOW_SECONDS,
                    int(row["label"]),
                    int(row["boundary_interior"]),
                    native,
                    reference,
                    abs(native - reference),
                    int(native >= 0.5),
                    int(reference >= 0.5),
                )
            )


def run(args):
    overall_started = timestamp()
    dataset_root = get_dataset(args.split)
    executable = get_cpp_executable(args.cpp_executable)
    pulsevad, model = load_reference_model()
    corpus_rows, audio_paths, corpus = load_audio_and_labels(dataset_root, args.split)

    native_scores, native_times, native_run = read_native_scores(executable, dataset_root)
    python_scores, python_times, python_run = run_python_reference(
        pulsevad, model, audio_paths
    )
    keys = [(row["file"], row["window_index"]) for row in corpus_rows]
    expected_keys = set(keys)
    if (
        len(native_scores) != len(keys)
        or len(python_scores) != len(keys)
        or set(native_scores) != expected_keys
        or set(python_scores) != expected_keys
    ):
        raise RuntimeError(
            "Native/Python score rows do not match the annotated corpus windows "
            f"(expected {len(expected_keys)}, native {len(native_scores)}, "
            f"Python {len(python_scores)})"
        )

    labels = [row["label"] for row in corpus_rows]
    interior_mask = np.asarray([row["boundary_interior"] for row in corpus_rows])
    all_mask = np.ones(len(corpus_rows), dtype=bool)
    native_values = [native_scores[key] for key in keys]
    python_values = [python_scores[key] for key in keys]
    differences = np.abs(np.asarray(native_values) - np.asarray(python_values))
    output = Path(args.output) if args.output else (
        PROJECT_ROOT / ".data" / f"pulsevad-benchmark-{datetime.now():%Y%m%d-%H%M%S}.json"
    )
    window_details = (
        output.with_name(output.stem + "-windows.csv")
        if args.window_details else None
    )
    split_masks = {
        split_name: np.asarray(
            [row["file"].startswith(split_name + "/") for row in corpus_rows]
        )
        for split_name in ("train", "test")
    }

    def quality_report(values):
        return {
            "all_windows": [
                quality_metrics(labels, values, all_mask, threshold)
                for threshold in THRESHOLDS
            ],
            "outside_boundary_collar": [
                quality_metrics(labels, values, interior_mask, threshold)
                for threshold in THRESHOLDS
            ],
            "by_split": {
                split_name: {
                    "all_windows": [
                        quality_metrics(labels, values, split_mask, threshold)
                        for threshold in THRESHOLDS
                    ],
                    "outside_boundary_collar": [
                        quality_metrics(
                            labels, values, split_mask & interior_mask, threshold
                        )
                        for threshold in THRESHOLDS
                    ],
                }
                for split_name, split_mask in split_masks.items()
                if np.any(split_mask)
            },
        }

    scores = {
        "native_cpp": {
            "latency": summarize_latency([native_times[key] for key in keys]),
            "quality": quality_report(native_values),
        },
        "official_python": {
            "latency": summarize_latency([python_times[key] for key in keys]),
            "quality": quality_report(python_values),
        },
    }

    result = {
        "started_at": overall_started,
        "finished_at": timestamp(),
        "evaluation_split": args.split,
        "window_details": str(window_details) if window_details else None,
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_processors": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "soundfile": sf.__version__,
            "scikit_learn": sklearn.__version__,
            "huggingface_hub": huggingface_hub_version,
            "pytorch_device": "CPU; one intra-op and one inter-op thread",
            "reference_package": f"pulsevad=={pulsevad.__version__}",
        },
        "corpus": corpus,
        "model_parity": {
            "windows": len(keys),
            "maximum_absolute_score_error": float(np.max(differences)),
            "mean_absolute_score_error": float(np.mean(differences)),
            "rmse": float(np.sqrt(np.mean(np.square(differences)))),
            "pearson_correlation": float(np.corrcoef(native_values, python_values)[0, 1]),
            "decision_disagreements": {
                str(threshold): int(
                    np.count_nonzero(
                        (np.asarray(native_values) >= threshold)
                        != (np.asarray(python_values) >= threshold)
                    )
                )
                for threshold in THRESHOLDS
            },
        },
        "results": scores,
        "native_run": native_run,
        "python_run": python_run,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    if window_details:
        write_window_details(window_details, corpus_rows, native_scores, python_scores)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nFull machine-readable report: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpp-executable",
        help="Use an already-built native benchmark executable instead of building it.",
    )
    parser.add_argument(
        "--split",
        choices=("test", "all"),
        default="all",
        help="Evaluate all published train/test audio (default) or only the 10-minute test split.",
    )
    parser.add_argument("--output", help="Write the JSON report to this path.")
    parser.add_argument(
        "--window-details",
        action="store_true",
        help="Also write a per-window CSV with labels, scores, and score errors.",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()

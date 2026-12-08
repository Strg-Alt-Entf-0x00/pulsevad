# PulseVAD C++

Portable C++20 inference and windowed streaming adapter for the MIT-licensed
PulseVAD 2.1k model. The runtime has no Python, ONNX Runtime, GGML, ESP-IDF, or
network dependency.

## Status

This project is at the native-core validation stage. Its deterministic tests
compare model scores against the official PulseVAD 0.1.3 PyTorch model and
NumPy frontend. It is not yet validated for TelAIphone microphones, user WAV
recordings, headset noise, or production speech detection quality.

PulseVAD expects mono 16 kHz audio and analyzes one 3,200-sample (200 ms)
window at a time. The streaming adapter accepts arbitrary sample chunk sizes
and emits a result only when a complete window is available. It does not
resample input or classify partial final windows.

## Build and test

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

For a local single-window latency measurement in Release mode:

```powershell
cmake --build build --config Release --target pulsevad-bench
.\build\Release\pulsevad-bench.exe
```

The benchmark reports mean and percentile inference latency on the current
machine; it is informational and does not impose a hardware-dependent test
threshold.

## Local WAV evaluation

Build the WAV inference example and run it against the local fixture set:

```powershell
cmake --build build --config Release --target pulsevad-wav-inference
.\build\Release\pulsevad-wav-inference.exe
```

By default, the example scans `.data/raw/audio/`; it also accepts one WAV path or
another directory. It supports PCM16 mono 16 kHz RIFF/WAVE files, processes
complete non-overlapping 200 ms windows, and reports per-file score summaries,
shares above 0.30/0.50/0.70, and inference latency as CSV on stdout. Trailing
partial windows are reported but not classified. Errors such as unsupported
WAV formats are explicit and fail the run.

The [basic example](examples/pulsevad_basic/README.md) shows inference on a
single PCM buffer without any audio or file-format dependencies. The
[WAV example](examples/pulsevad_wav_inference/README.md) includes a small WAV
reader for testing/evaluation; it is not part of the core library API.
Examples are enabled for a top-level build and can be disabled when embedding
the library with `-DPULSEVAD_BUILD_EXAMPLES=OFF`.

The optional [WASAPI microphone example](examples/pulsevad_wasapi_microphone/README.md)
fetches the pinned `windows-audio-session-api` Git revision when enabled and
requires MSVC on Windows:

```powershell
cmake -S . -B build-wasapi `
  -DPULSEVAD_BUILD_WASAPI_EXAMPLE=ON
cmake --build build-wasapi --config Release --target pulsevad-wasapi-microphone
```

WASAPI is not fetched unless the optional example is enabled, and is never
linked into the portable PulseVAD core.

The fixture folders (`speech`, `noise`, `music`, `singing`, and `other`) are
coarse categories, not frame-level ground-truth annotations. The report is
useful for comparing scores and finding suspicious false activations, but its
threshold shares are not accuracy, recall, or false-positive rates. Those
metrics require labeled speech intervals and an agreed evaluation protocol.

When `.data/raw/audio/` contains WAV files at CMake configure time, CTest also
registers an optional local-fixture smoke test. It checks every WAV, arbitrary streaming
chunk boundaries, exact window positions, finite scores, and parity between
streaming and direct inference. This is an input/inference regression check,
not an acoustic quality test; CI without the private/local dataset runs the
portable synthetic goldens and WAV-parser tests instead.

The project is also suitable for a regular CMake subdirectory build:

```cmake
add_subdirectory(path/to/pulsevad.cpp)
target_link_libraries(app PRIVATE PulseVAD::pulsevad)
```

## API example

```cpp
#include <pulsevad/pulsevad.hpp>

pulsevad::StreamingDetector detector;
std::span<const float> captured_samples = /* mono float PCM at 16 kHz */;
for (const pulsevad::WindowResult& result : detector.push(captured_samples)) {
    // result.speech_probability is the raw model score.
    // result.is_speech applies the configured duration hysteresis.
}
```

The default segmentation configuration follows the ESP project defaults:
threshold `0.50`, minimum speech duration `100 ms`, minimum silence duration
`200 ms`. Durations are evaluated at 200-ms window boundaries.

Each `Detector::probability` call uses per-call scratch state. Separate
detectors, or concurrent calls to the stateless detector, do not share mutable
inference buffers. A `StreamingDetector` is stateful and must not be mutated
concurrently.

## Model files and reproducibility

`models/py/pulsevad_2.1k.pth` and `models/py/mel_filterbank.npy` are the
unmodified official PulseVAD 0.1.3 source artifacts under the upstream MIT
license. They are inputs for development-time conversion, not files loaded by
the compiled runtime. The runtime compiles the generated C++ constants in
`src/model_data.hpp` directly into the library; it does not load a model file
at runtime.

To fetch or restore the pinned upstream artifacts, run
`tools-py\pulsevad_download_models_py.bat`. It verifies the official PyPI wheel
and each extracted file against the SHA-256 values in the downloader catalog.
Existing files with different contents are preserved unless `--force` is
provided.

To regenerate the C++ header after changing either source artifact, install
NumPy and PyTorch in a development environment, then run:

```powershell
python tools-py\pulsevad_models_converter\pulsevad_convert_models.py
```

The exporter validates tensor shapes, finite values, mel-filterbank layout,
and sparse-filter structure before writing. It records SHA-256 hashes in the
generated header. No Python packages or model downloads are needed to build or
run the C++ library.

The `.data/raw/audio/` tree is a local evaluation dataset, kept out of source
control. Its current WAV files are mono, 16 kHz, 16-bit PCM, matching the
detector's input format.

## Verification scope

The golden tests are independent model-score references produced using the
official package's `frontend_np.py` and TorchScript model from PyPI
`pulsevad==0.1.3`. They cover deterministic synthetic signals and the complete
front-end/model path; they are not a substitute for testing real speech,
noise, false-positive rates, or end-to-end live latency.

## Third-party notices

### PulseVAD model and Mel filterbank

The files in `models/py/` and the generated model constants in
`src/model_data.hpp` are derived from PulseVAD 0.1.3, Copyright (c) 2026
Aydin Adnan, and are distributed under the MIT License reproduced in
`models/py/LICENSE`.

Upstream: <https://github.com/AydinAdnan/PulseVAD>\
Package: <https://pypi.org/project/pulsevad/0.1.3/>\
Verified upstream revision: `af25e79d66830a3fee74541812721f6158fc92b5`

The portable C++ inference and DSP implementation in this repository is a
separate implementation of the documented model and frontend contract.

The local ESP32-P4 integration at
`D:\github-repositorys\ESP32\esp32-p4-idf-pulsevad` was consulted as an
implementation reference. Its public API and model dimensions inform the
desktop adapter; no source files or generated model data from that working
tree are included here. That project is MIT-licensed.

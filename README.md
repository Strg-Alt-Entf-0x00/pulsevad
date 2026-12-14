# PulseVAD C++

Portable C++20 inference and windowed streaming adapter for the PulseVAD 2.1k
model. The runtime has no Python, ONNX Runtime, GGML, ESP-IDF, or network
dependency.

## Status

The project is at the native-core validation stage. Deterministic tests compare
model scores against the official PulseVAD 0.1.3 PyTorch model and NumPy
frontend. It is not yet validated for live microphones, user recordings,
headset noise, or production speech-detection quality.

PulseVAD expects mono 16 kHz audio and analyzes one 3,200-sample (200 ms)
window at a time. The streaming adapter accepts arbitrary sample chunk sizes
and emits results only for complete windows. It does not resample input or
classify a partial final window.

## Build and test

Requirements:

- CMake 3.21 or newer.
- A C++20 compiler.
- Visual Studio C++ tools for the Windows PowerShell build script.

On Windows, configure, build, and run the test suite with:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 -Configuration Release
```

Use `-Configuration Debug` for a Debug build. Build and test logs are recorded
automatically. The cross-platform CI workflow builds and tests on Windows,
Linux, and macOS.

To run the single-window benchmark:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 `
  -Target pulsevad-bench -RunTarget
```

To evaluate a local WAV file or directory:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 `
  -Target pulsevad-wav-inference -RunTarget `
  -TargetArguments C:\Audio\sample.wav
```

The WAV tool accepts PCM16 mono RIFF/WAVE at 16 kHz, processes complete
non-overlapping 200 ms windows, and reports score summaries and latency.
Without an explicit input path, it scans local evaluation fixtures when
available. Fixture folder names are coarse categories, not frame-level
ground-truth labels; threshold shares are not accuracy or false-positive rates.

The [basic example](examples/pulsevad_basic/README.md) demonstrates inference
on a single PCM buffer. The [WAV example](examples/pulsevad_wav_inference/README.md)
includes a small reader for evaluation and is not part of the core API.
Examples are enabled for a top-level build and can be disabled when embedding
the library with `-DPULSEVAD_BUILD_EXAMPLES=OFF`.

The optional [WASAPI microphone example](examples/pulsevad_wasapi_microphone/README.md)
requires Windows and MSVC. It fetches its pinned dependency only when enabled:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 `
  -WithWasapi -Target pulsevad-wasapi-microphone -RunTarget
```

The pinned dependency commit uses the PolyForm Noncommercial License 1.0.0;
its full terms and required copyright notice are included in this repository's
`LICENSE` and `THIRD_PARTY_NOTICES.md`. The optional microphone example is not
part of the installed PulseVAD library.

The project can also be added to another CMake build:

```cmake
add_subdirectory(path/to/pulsevad)
target_link_libraries(app PRIVATE PulseVAD::pulsevad)
```

For a standalone installation, `cmake --install <build-dir> --prefix <prefix>`
installs the static library, public headers, and license notices. The complete
project license and third-party MIT notice are installed under
`share/licenses/PulseVAD`.

## API example

```cpp
#include <pulsevad/pulsevad.hpp>

pulsevad::StreamingDetector detector;
std::span<const float> captured_samples; // Mono float PCM at 16 kHz.
for (const pulsevad::WindowResult& result : detector.push(captured_samples)) {
    // speech_probability is the raw model score.
    // is_speech applies the configured duration hysteresis.
}
```

The default segmentation configuration follows the ESP project defaults:
threshold `0.50`, minimum speech duration `100 ms`, and minimum silence
duration `200 ms`. Durations are evaluated at 200 ms window boundaries.

Each `Detector::probability` call uses per-call scratch state. Separate
detectors, or concurrent calls to the stateless detector, do not share mutable
inference buffers. A `StreamingDetector` is stateful and must not be mutated
concurrently.

## Performance reference

One Release-mode run on Windows 11 Pro, recorded 2026-12-13 03:18:49
(UTC+01:00), using MSVC 19.50.35722.0 and an AMD Ryzen 7 9800X3D:

| Measurement | Result |
| --- | ---: |
| Mean per 200 ms window | 0.11672 ms |
| p50 | 0.1174 ms |
| p95 | 0.1203 ms |
| p99 | 0.1388 ms |
| Mean real-time factor | 1713.51x |

The benchmark warms up for 20 windows and measures 500 generated 16 kHz
two-tone windows. This is a local CPU microbenchmark, not an end-to-end audio
or speech-quality result; performance varies by hardware and compiler.

## Model files and reproducibility

The upstream checkpoint and Mel filterbank are conversion inputs, not runtime
files. The C++ converter validates them and generates `src/model_data.hpp`,
which compiles the model constants into the library. The runtime does not load
model files.

Run the downloader to fetch the pinned official PulseVAD artifacts:

```powershell
tools-py\pulsevad_download_models_py.bat
```

It downloads the pinned official GitHub release files and verifies them
against SHA-256 values. Existing files with different contents are preserved
unless `--force` is provided.

To regenerate the C++ header, install NumPy and PyTorch in a development
environment and run:

```powershell
python tools-py\pulsevad_models_converter\pulsevad_convert_models.py
```

The exporter validates tensor shapes, finite values, Mel-filterbank layout,
and sparse-filter structure before writing. It records SHA-256 hashes in the
generated header. No Python packages or model downloads are needed to build or
run the C++ library.
Maintainers can still use `pulsevad::convert_model` with a Safetensors export
to regenerate the compile-time `src/model_data.hpp`. That build-time route is
not needed by host apps; they should use `convert_official_model` and the
loadable `.pulsevad` file. No Python or PyTorch package is needed to build,
convert, or run the native app path.

When local WAV fixtures are present at configure time, CTest registers an
additional fixture test. It checks WAV decoding, arbitrary streaming chunk
boundaries, window positions, finite scores, and parity between streaming and
direct inference. This is an input/inference regression check, not an acoustic
quality test. CI without the private dataset runs the portable synthetic
goldens and WAV-parser tests.

## License

The original C++ implementation is provided under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use of the
original project code is not covered. To discuss separate written permission,
contact the project owner through
[GitHub](https://github.com/Strg-Alt-Entf-0x00); terms are handled individually
rather than published as a price list.

The upstream model and generated model constants retain the upstream MIT
license. Other third-party materials retain their own licenses. See
[Third-Party Notices](THIRD_PARTY_NOTICES.md).

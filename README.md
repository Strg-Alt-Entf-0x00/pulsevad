# PulseVAD C++

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/Strg-Alt-Entf-0x00/pulsevad)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C++-20-orange.svg)](https://isocpp.org/)
[![Status](https://img.shields.io/badge/status-release--ready-brightgreen.svg)]()

Portable C++20 inference and windowed streaming adapter for the PulseVAD 2.1k
model. The runtime has no Python, ONNX Runtime, GGML, ESP-IDF, or network
dependency.

## Status

PulseVAD C++ is a release-ready, portable C++20 inference library for the
PulseVAD 2.1k model. It provides native windowed inference, streaming
segmentation, and optional runtime-model conversion without a Python or
machine-learning runtime dependency. Reproducible performance and corpus
benchmark results are recorded below.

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

To evaluate a local WAV file or directory, replace the example path with a
file or directory that exists on your machine:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 `
  -Target pulsevad-wav-inference -RunTarget `
  -TargetArguments path\to\sample.wav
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
# Link this target only if the application uses the conversion API.
target_link_libraries(app PRIVATE PulseVAD::converter)
```

For a standalone installation, `cmake --install <build-dir> --prefix <prefix>`
installs the static libraries, public headers, CMake package, and license
notices. The complete project license and third-party MIT notice are installed
under `share/licenses/PulseVAD`. A consuming CMake project can use the
installed targets:

```cmake
find_package(PulseVAD CONFIG REQUIRED)
target_link_libraries(app PRIVATE PulseVAD::pulsevad PulseVAD::converter)
```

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

### Native C++ versus the official Python implementation

The full comparison ran from **2026-12-15 23:57:06** to **2026-12-16
00:05:19 (UTC+01:00)**. The native scoring pass ran from **23:57:15 to
23:58:44**; the official Python pass ran from **23:58:45 to 00:05:09**.
Both evaluated the same 714,000 complete, non-overlapping 200 ms windows
using the same FP32 2.1k model. The Python source was PulseVAD 0.1.3 at
upstream revision
[`af25e79d66830a3fee74541812721f6158fc92b5`](https://github.com/AydinAdnan/PulseVAD/tree/af25e79d66830a3fee74541812721f6158fc92b5).
The shared model checkpoint SHA-256 is
`37f3ff5db87e6e2f2beec9a31e05e7b0d7b7b48030d7c93365d094e661a6f4b6`.

| Environment | Result |
|---|---|
| Operating system | Windows 11 Pro, build 26200, x64 |
| CPU and memory | AMD Ryzen 7 9800X3D, 8 cores / 8 threads; 31.1 GiB RAM |
| Native compiler | MSVC 19.50.35722.0, CMake 4.3.2, Release configuration |
| Python reference | PulseVAD 0.1.3, Python 3.13.14, PyTorch 2.11.0+cu128 |
| Python metric/data packages | NumPy 2.5.4, scikit-learn 1.9.0, SoundFile 0.13.1, Hugging Face Hub 0.36.2 |
| Execution device | CPU for both; PyTorch intra-op and inter-op threads set to 1; no GPU used |
| Corpus | AVA-Speech human-speech annotations, pinned revision `fefdf18c196e4b3de0c2cf84652e3983efb8530d` |
| Audio evaluated | 160 mono PCM16 clips at 16 kHz; 142,800 s (39 h 40 min); 22,051 annotated speech intervals |
| Evaluation units | 714,000 complete 200 ms windows: 711,000 train-partition and 3,000 test-partition windows |

The reference implementation was loaded with `load_pulsevad(onnx=False,
quantized=False, model_type="2.1k", device="cpu")` and scored with its
`predict_window` API. Both implementations received the same PCM16 audio as
float32 samples. Each warmed up on 20 windows. Per-window inference latency
excludes audio decoding, model loading, dataset download, and process startup;
the Python measurement includes its NumPy frontend and Python call overhead.
Percentiles use the nearest-rank definition; real-time factor is 200 ms divided
by mean inference latency. This is one CPU run without controlled thermal state
or process-affinity pinning.

| Implementation | Mean / 200 ms window | p50 | p95 | p99 | Mean real-time factor |
|---|---:|---:|---:|---:|---:|
| Native C++ Release | **0.1159 ms** | 0.1149 ms | 0.1178 ms | 0.1330 ms | **1,725x** |
| Official Python / PyTorch CPU | 0.5310 ms | 0.5176 ms | 0.5929 ms | 0.7818 ms | 377x |

On this machine and benchmark, native inference was **4.58x faster** by mean
per-window latency. This is a CPU-only local result, not a hardware-independent
performance guarantee.

#### Numerical parity

| Comparison across 714,000 windows | Result |
|---|---:|
| Maximum absolute score difference | `2.64e-5` |
| Mean absolute score difference | `1.55e-7` |
| Score RMSE | `3.09e-7` |
| Pearson score correlation | `0.99999999999936` |
| Speech-decision disagreements at thresholds 0.30 / 0.50 / 0.70 | **0 / 0 / 1** |

The single disagreement at threshold `0.70` is a cutoff-edge floating-point
case: native score `0.700000048`, Python score `0.699999988`. The scores differ
by approximately `6.0e-8` and fall on opposite sides of the threshold. There
were no decision disagreements at `0.30` or `0.50`, including across all
714,000 windows.

#### Speech-detection metrics against the published annotations

Annotation endpoints were mapped to the nearest 16 kHz sample. A 200 ms
window is labelled speech when the union of its overlap with human-speech
intervals is at least 1,600 samples (100 ms). For collar-filtered results,
windows whose centers are within 200 ms of any annotation onset or offset are
excluded. Metrics use raw scores at a fixed `0.50` threshold; streaming
duration hysteresis is not applied, and no threshold was fitted on this corpus.
The table reports native C++ results. At `0.50`, native C++ and Python have
identical decisions and confusion counts on every window.

| Evaluation scope | Windows | Speech prevalence | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All clips, all windows | 714,000 | 0.5247 | 0.7708 | 0.7765 | 0.8710 | 0.6612 | 0.8919 | 0.7517 | 0.8451 | 0.8809 |
| All clips, outside boundary collar | 634,611 | 0.5199 | 0.7834 | 0.7877 | 0.8767 | 0.6789 | 0.8966 | 0.7652 | 0.8566 | 0.8894 |
| AVA train partition, all windows | 711,000 | 0.5247 | 0.7708 | 0.7765 | 0.8710 | 0.6610 | 0.8920 | 0.7516 | 0.8451 | 0.8808 |
| AVA train partition, outside collar | 631,945 | 0.5199 | 0.7833 | 0.7877 | 0.8767 | 0.6787 | 0.8966 | 0.7651 | 0.8566 | 0.8894 |
| AVA test partition, all windows | 3,000 | 0.5377 | 0.7793 | 0.7863 | 0.8689 | 0.6944 | 0.8782 | 0.7719 | 0.8474 | 0.8896 |
| AVA test partition, outside collar | 2,666 | 0.5356 | 0.7911 | 0.7969 | 0.8719 | 0.7150 | 0.8788 | 0.7857 | 0.8603 | 0.8994 |

Threshold sensitivity on the full corpus (native C++; the Python implementation
differs by one borderline decision at `0.70`):

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.30 | 0.7880 | 0.7654 | 0.7765 |
| 0.50 | 0.8710 | 0.6612 | 0.7517 |
| 0.70 | 0.9770 | 0.3489 | 0.5142 |

The dataset is [AVA-Speech human VAD annotations](https://huggingface.co/datasets/nccratliri/vad-human-ava-speech/tree/fefdf18c196e4b3de0c2cf84652e3983efb8530d),
published under Apache-2.0 and derived from [AVA-Speech (Chaudhuri et al.,
Interspeech 2018)](https://arxiv.org/abs/1808.00606). The full report includes
all 158 train-partition clips and both test-partition clips. The partition
named `train` is not PulseVAD model-training data: the pinned upstream recipe
uses LibriSpeech and MUSAN rather than AVA-Speech
([reproduction notes](https://github.com/AydinAdnan/PulseVAD/blob/af25e79d66830a3fee74541812721f6158fc92b5/REPRODUCE.md)).

These results apply to the pinned AVA-Speech corpus and the system above. Its
published test partition contains only two clips, and adjacent 200 ms windows
within a recording are correlated; no confidence intervals are claimed. Treat
these values as a reproducible corpus benchmark, not a population-wide quality
estimate. Validate against target recordings when deploying in a different
audio domain.

To reproduce the corpus comparison on Windows, install the optional Python
benchmark dependencies and run the tool. It downloads the pinned corpus split,
builds the native benchmark target in Release mode, and writes a
machine-readable report. The default run evaluates all published AVA-Speech
train and test clips (about 4.3 GiB); pass `--split test` for the 10-minute
test-only run. Add `--window-details` to also save aligned per-window labels,
scores, and C++/Python score differences for follow-up error analysis:

```powershell
python -m pip install "pulsevad[torch]==0.1.3" huggingface_hub soundfile scikit-learn
python tools-py\pulsevad_benchmark.py --window-details
```

The benchmark is optional and adds no Python or machine-learning dependency to
the PulseVAD C++ runtime.

### Historical synthetic single-window benchmark

One Release-mode run on Windows 11 Pro, recorded 2026-12-13 03:18:49
(UTC+01:00), using MSVC 19.50.35722.0 and an AMD Ryzen 7 9800X3D:

| Measurement | Result |
| --- | ---: |
| Mean per 200 ms window | 0.11672 ms |
| p50 | 0.1174 ms |
| p95 | 0.1203 ms |
| p99 | 0.1388 ms |
| Mean real-time factor | 1713.51x |

This older microbenchmark warms up for 20 windows and measures 500 generated
16 kHz two-tone windows. It is a synthetic CPU timing reference, not an
end-to-end audio or speech-quality result; performance varies by hardware and
compiler.

## Native model conversion and app integration

The host application can link the native converter and convert the pinned
official model checkpoint plus its non-pickled NumPy Mel filterbank directly
to a small versioned PulseVAD runtime-model file. The C++ reader is restricted
to the exact upstream checkpoint revision and a non-executing allowlist of PyTorch ZIP /
pickle tensor metadata; it never invokes Python, imports PyTorch, or executes
pickle instructions. Unknown checkpoint revisions and unsupported encodings
fail explicitly.

Run the downloader to fetch the pinned official PulseVAD artifacts:

```powershell
tools-py\pulsevad_download_models_py.bat
```

It downloads the pinned upstream GitHub files and verifies them against
SHA-256 values. Existing files with different contents are preserved unless
`--force` is provided.

The converter API is available from `<pulsevad/converter.hpp>` and installs as
`PulseVAD::converter`. This is the runtime path used by an embedding app:

```cpp
#include <pulsevad/converter.hpp>
#include <pulsevad/pulsevad.hpp>
#include <array>

pulsevad::convert_official_model({
    "pulsevad_2.1k.pth",
    "mel_filterbank.npy",
    "models/pulsevad.pulsevad",
});

pulsevad::Detector detector("models/pulsevad.pulsevad");
std::array<float, pulsevad::window_samples> window{};
const float score = detector.probability(window);
```

`Detector` and `StreamingDetector` can load this runtime model directly.
Conversion validates the official source checksums, all 24 tensor names/shapes,
finite values, the fixed model manifest, and the sparse Mel layout. It writes a
checksummed runtime file and atomically publishes it without replacing an
existing destination. This format is deliberately not GGUF: PulseVAD has its
own small C++ inference runtime and does not depend on GGML.

Maintainers can still use `pulsevad::convert_model` with a Safetensors export
to regenerate the compile-time `src/model_data.hpp`. That build-time route is
not needed by host apps; they should use `convert_official_model` and the
loadable runtime-model file. No Python or PyTorch package is needed to build,
convert, or run the native app path.

The installed native converter CLI supports both conversion routes:

```powershell
pulsevad-convert official pulsevad_2.1k.pth mel_filterbank.npy pulsevad.pulsevad
pulsevad-convert header model.safetensors mel_filterbank.npy model_data.hpp
```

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

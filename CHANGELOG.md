# Changelog

All notable changes to PulseVAD C++ are documented here.

## Unreleased

- Added `PULSEVAD_ARCHITECTURE` normalization and Visual Studio platform
  validation in CMake, using the normalized architecture for CPack package names.
- Updated `build.ps1` and `benchmarks/run_benchmark.ps1` with `-Architecture`
  (`x86`, `x64`, `arm64`) and standardized `.builds/<Configuration>-<Architecture>`
  and `.dist/<Configuration>-<Architecture>` output directories. Passed the
  selected generator and platform when building the installed-package consumer,
  cleaned up `_CPack_Packages` after packaging, and skipped test execution when
  the target architecture cannot run on the host.
- Updated CI to build and test `x86`, `x64`, and `arm64` on Windows with
  benchmarks enabled, and added explicit `-DCMAKE_BUILD_TYPE=Release` plus
  installed-package consumer verification on Linux and macOS.
- Replaced the frontend's 512-point complex radix-2 FFT (with iterative twiddle
  drift) with a precomputed 256-point radix-4 real FFT in `double`, fused
  pre-emphasis summation, and removed redundant normalization padding buffers.
  Reduced inference stack workspace from ~32 KiB to ~3.3 KiB, switched
  `pointwise` to unit-stride layout, removed per-tap branches in `depthwise`,
  and used IEEE-754 exponent bitmask validation for finite float32 checks.
  Added a unified internal SIMD header (`src/simd.hpp`) providing ARM64 NEON
  (`float64x2_t` / `float32x4_t`), x64 and SSE2-enabled x86 SSE2 (`__m128d` /
  `__m128` with unaligned loads/stores), and a portable scalar fallback.
  Differential testing over 1,027 diverse signals (1,381,315 floats) across
  ARM64 NEON, x64 SSE2, x86 SSE2, x86 IA32 scalar, and the earlier radix-2
  baseline measured `0/0/0` threshold disagreements at `0.30/0.50/0.70` in every
  pairwise comparison, with max probability error at most `7.15e-7` and max
  feature error `1.49e-8` (NEON), `3.58e-6` (SSE2), and `1.62e-5` (IA32 scalar
  x87). On Snapdragon 7c Gen 2 (ARM64, MSVC 19.44 Release), synthetic latency
  improved from `0.42260 ms` p50 / `0.47353 ms` mean (`473.3x` / `422.4x` RTF)
  to `0.09505 ms` p50 / `0.09654 ms` mean (`2,104.1x` / `2,071.8x` RTF over
  2,000 windows; `0.09182 ms` p50 / `0.09263 ms` mean over 500 windows).
- Switched `StreamingDetector::push` to bulk chunk copying and zero-copy direct
  inference for aligned full windows.
- Enforced `std::locale::classic()` in `converter.cpp` header generation and
  `.npy` shape parsing as well as benchmark JSON formatting.
- Reused the validated WAV reader (`wav_reader.cpp`) in `pulsevad-benchmark`
  (fixing odd-sized RIFF chunk handling and read checks) and added `p99` and
  `stddev` metrics to console and JSON benchmark output.
- Fixed `pulsevad-converter-tests` to compile generated `model_data.hpp` with
  the configured non-MSVC compiler on Windows (for example LLVM-MinGW Clang)
  instead of skipping when `INCLUDE` is unset.
- Accumulated exact integer threshold counts in `pulsevad-wav-inference`.
- Added raw synthetic timing samples and JSON benchmark reports with model
  load, warm-up, corpus, and build-provenance measurements.
- The benchmark runner records model and corpus hashes plus available machine
  metadata; corrected real-time-factor calculation and deterministic corpus
  ordering.
- Added an optional public `benchmarks/` target with synthetic inference timing
  and an explicit external corpus-directory interface.
- Move the Windows live-microphone check from public examples to an opt-in
  manual-test target that is not installed or included in release packages.
- Standardized local model, build, and log storage without changing the public
  runtime API.
- Added a timestamped Windows build, test, and example runner.
- Track the optional WASAPI dependency from the organization's `main` branch.
- Added the PolyForm Noncommercial license for original project code and
  retained upstream model licensing notices.
- Added a dated single-window benchmark reference and corrected the CI test
  invocation for CTest.
- Added a repeatable, pinned AVA-Speech corpus comparison between native C++
  and the official Python implementation, including per-window score export,
  parity metrics, CPU latency, and annotated speech-quality metrics.
- Added CPack ZIP output and an installed-package consumer test to the
  canonical full build.

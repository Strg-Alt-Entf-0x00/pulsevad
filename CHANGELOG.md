# Changelog

All notable changes to PulseVAD C++ are documented here.

## Unreleased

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

# Changelog

All notable changes to PulseVAD C++ are documented here.

## Unreleased

- Standardized local model, build, and log storage without changing the public
  runtime API.
- Added a timestamped Windows build, test, and example runner.
- Pinned the optional WASAPI dependency to a commit.
- Added the PolyForm Noncommercial license for original project code and
  retained upstream model licensing notices.
- Added a dated single-window benchmark reference and corrected the CI test
  invocation for CTest.
- Added a repeatable, pinned AVA-Speech corpus comparison between native C++
  and the official Python implementation, including per-window score export,
  parity metrics, CPU latency, and annotated speech-quality metrics.
- Added CPack ZIP output and an installed-package consumer test to the
  canonical full build.

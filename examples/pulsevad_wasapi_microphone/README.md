# Windows microphone inference example

This optional Windows-only example requests a mono 16 kHz Int16 client stream
through the shared-mode WASAPI device and feeds Float32 callback samples to
PulseVAD in complete 200 ms windows. The
WASAPI callback only writes to a fixed-size single-producer/single-consumer
ring; inference, result formatting, and console I/O run on another thread.
If the bounded ring fills, the example reports dropped packets and resets its
VAD stream state.

The example verifies the negotiated client-stream format before starting
capture. Shared-mode WASAPI converts between this stream and the endpoint's
mix format; the library converts captured Int16 PCM to Float32 for its callback.
The core itself never resamples.

The `windows-audio-session-api` dependency remains external and optional:

```powershell
cmake -S . -B build `
  -DPULSEVAD_WASAPI_SOURCE_DIR="D:\github-repositorys\CPP\windows-audio-session-api"
cmake --build build --config Release --target pulsevad-wasapi-microphone
.\build\Release\pulsevad-wasapi-microphone.exe
```

The dependency's repository documentation currently disagrees with its
checked-in API and license metadata. This example follows the local
`include/wasapi` API. Confirm that repository's published licensing terms
before redistributing a product that bundles it.

The capture callback is realtime-sensitive; do not put PulseVAD inference,
console output, blocking operations, or dynamic allocations inside it.

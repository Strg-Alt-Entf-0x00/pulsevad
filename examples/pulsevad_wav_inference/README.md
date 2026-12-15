# WAV inference example

This command-line example evaluates a WAV file or recursively scans a
directory. It accepts PCM16 mono RIFF/WAVE at 16 kHz, infers full non-overlap
200 ms windows, and reports CSV score summaries and latency.
Replace the example path below with an existing WAV file on your machine.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 `
  -Target pulsevad-wav-inference -RunTarget
powershell -ExecutionPolicy Bypass -File build.ps1 `
  -Target pulsevad-wav-inference -RunTarget `
  -TargetArguments C:\Audio\sample.wav
```

Without an explicit input path, it scans local evaluation fixtures when
available. Folder names are not frame-level labels, so threshold shares in the
output must not be interpreted as false-positive or recall rates.

Microphone capture is intentionally not included: it needs a selected
platform audio backend and device/error policy. The PulseVAD core takes PCM
buffers and has no capture dependency.

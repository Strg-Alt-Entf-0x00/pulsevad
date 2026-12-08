# WAV inference example

This command-line example evaluates a WAV file or recursively scans a
directory. It accepts PCM16 mono RIFF/WAVE at 16 kHz, infers full non-overlap
200 ms windows, and reports CSV score summaries and latency.

```powershell
cmake -S . -B build
cmake --build build --config Release --target pulsevad-wav-inference
.\build\Release\pulsevad-wav-inference.exe
.\build\Release\pulsevad-wav-inference.exe .\.data\raw\audio\speech\speech-mic-test.wav
```

By default, it scans `.data/raw/audio/`. Folder names are not frame-level
labels, so threshold shares in the output must not be interpreted as
false-positive or recall rates.

Microphone capture is intentionally not included: it needs a selected
platform audio backend and device/error policy. The PulseVAD core takes PCM
buffers and has no capture dependency.

# PulseVAD WASAPI microphone manual test

This Windows-only manual test captures from the default microphone and feeds
mono 16 kHz audio to PulseVAD in complete 200 ms windows. It checks the
negotiated capture format and reports each speech score. Capture uses a
bounded single-producer/single-consumer ring; inference and console output run
outside the WASAPI callback.

Build and run it explicitly on Windows with MSVC:

```powershell
.\build.ps1 -WithWasapiManualTest `
  -Target pulsevad-manual-wasapi-microphone -RunTarget
```

The pinned Windows audio dependency is fetched only for this option. The
manual target is not registered with CTest, installed, or included in release
packages. Portable WAV inference remains available through the normal example
on supported build platforms.

The pinned dependency's checked-in license terms are recorded in the
repository's `THIRD_PARTY_NOTICES.md`. Verify the resolved dependency revision
and its license before redistributing a product that bundles it.

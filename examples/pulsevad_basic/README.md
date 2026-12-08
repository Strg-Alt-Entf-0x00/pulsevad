# Basic C++ API example

This dependency-free example synthesizes one 200 ms, 16 kHz mono float window
and sends it through `StreamingDetector`. Replace the generated samples with
your own correctly formatted PCM from an audio capture or decoding library.

The synthetic tone only demonstrates the API and is not speech or a VAD
quality test.

From the project root:

```powershell
cmake -S . -B build
cmake --build build --config Release --target pulsevad-basic
.\build\Release\pulsevad-basic.exe
```

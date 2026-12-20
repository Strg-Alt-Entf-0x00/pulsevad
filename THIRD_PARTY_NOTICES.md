# Third-Party Notices

## PulseVAD model and Mel filterbank

The upstream checkpoint, Mel filterbank, and the generated model constants in
`src/model_data.hpp` are derived from PulseVAD 0.1.3, Copyright (c) 2026 Aydin
Adnan. They are licensed under the MIT License:

```text
MIT License

Copyright (c) 2026 Aydin Adnan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Upstream source: <https://github.com/AydinAdnan/PulseVAD>
Pinned package: <https://pypi.org/project/pulsevad/0.1.3/>
Verified upstream revision: `af25e79d66830a3fee74541812721f6158fc92b5`

## Optional Windows manual-test dependency

The WASAPI microphone manual test can fetch
<https://github.com/Strg-Alt-Entf-0x00/windows-audio-session-api> from its
`main` branch when the manual-test option is enabled. At the time of this
update, its `LICENSE` identifies the dependency as PolyForm Noncommercial
1.0.0 and carries the same required copyright notice as this project's
license. The full terms and required notice are included in this repository's
`LICENSE`. Since `main` moves, release provenance must record the resolved
commit and recheck its license. The manual test is opt-in and is not installed
or included in release packages.

# Third-party notices

## PulseVAD model and Mel filterbank

The files in `models/py/` and the generated model constants in
`src/model_data.hpp` are derived from PulseVAD 0.1.3, Copyright (c) 2026
Aydin Adnan, and are distributed under the MIT License reproduced in
`models/py/LICENSE`.

Upstream: <https://github.com/AydinAdnan/PulseVAD>
Package: <https://pypi.org/project/pulsevad/0.1.3/>
Verified upstream revision: `af25e79d66830a3fee74541812721f6158fc92b5`

The portable C++ inference and DSP implementation in this repository is a
separate implementation of the documented model and frontend contract.

The local ESP32-P4 integration at
`D:\github-repositorys\ESP32\esp32-p4-idf-pulsevad` was consulted as an
implementation reference. Its public API and model dimensions inform the
desktop adapter; no source files or generated model data from that working
tree are included here. That project is MIT-licensed.

# NOTICE

This repository is licensed under the **Mozilla Public License 2.0** (see `LICENSE`).
The notices below are retained under MPL-2.0 §3.4 and must be preserved in
redistributions.

## Upstream provenance

| Project | License | Relationship |
|---|---|---|
| [KCKT0112/GAME-ggml](https://github.com/KCKT0112/GAME-ggml) | MIT (Copyright 2026 KCKT0112) | This work grew out of it; the model, operator set and weight layout first ported there are built upon here. |
| [openvpi/GAME](https://github.com/openvpi/GAME) | MIT | Retained as the PyTorch parity reference. |

The MIT grants issued by these upstream authors are irrevocable and are **not**
superseded by this repository's license: portions derived from their code remain
available under the MIT License as well.

### KCKT0112/web-game

[KCKT0112/web-game](https://github.com/KCKT0112/web-game) is **unlicensed**
(no license file, i.e. all rights reserved by default). It is referenced only as
a *design-language* reference for the Electron UI (`ui/`) — light theme, drop
zone, status dots, 88-key piano roll, log console. **No source code was taken
from it**; every file under `ui/` was authored in this repository. Users
redistributing the UI should be aware of this distinction.

## Third-party components

None of these are vendored — they are fetched at configure time by
`cmake/Dependencies.cmake`, and each upstream `LICENSE*` file is preserved under
`build/_deps/<name>-src/`.

| Component | License | SPDX | Use |
|---|---|---|---|
| [ggml](https://github.com/ggml-org/ggml) | MIT | MIT | tensor engine |
| [pocketfft](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) | BSD-3-Clause | BSD-3-Clause | FFT / filterbank |
| [dr_libs](https://github.com/mackron/dr_libs) (dr_wav) | Public domain / MIT-0 | `Unlicense OR MIT-0` | WAV I/O (CLI) |
| [GoogleTest](https://github.com/google/googletest) | BSD-3-Clause | BSD-3-Clause | tests only |

## In-repo ggml patches

`cmake/patches/` holds two ggml patches authored in this repository
(`ggml-metal-binary-archive`, `ggml-vulkan-pipeline-cache`) and is covered by
this repository's MPL-2.0 license — no third-party code is involved.

## Trademarks

"DiffSinger" and "OpenUTAU" are trademarks of their respective owners; this
project is not affiliated with them.

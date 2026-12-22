# Third-party notices

HyperFlare-Server is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp).

- The project is licensed under the MIT License, see [LICENSE](LICENSE):
  Copyright (c) 2023-2026 The ggml authors, and
  Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- Files that NVIDIA added or modified carry an NVIDIA copyright notice and
  `SPDX-License-Identifier: MIT`. Files inherited from llama.cpp keep their upstream notices.
- This file lists the third-party components in the source tree and in the
  binaries, with their licenses and copyright notices. Each component stays under
  its own license. Where a license file is kept in the repository, its path is given.

Release 1.0.0. Verified against the source tree on 2026-12-22.

## 1. Vendored in this repository (in the source and linked into the binaries)

| Component | Version | Location | License | Copyright |
|---|---|---|---|---|
| cpp-httplib | 0.70.0 | `vendor/cpp-httplib` | MIT | Copyright (c) 2017 yhirose |
| nlohmann/json | 3.12.0 | `vendor/nlohmann`, license in `licenses/LICENSE-jsonhpp` | MIT | Copyright (c) 2013-2025 Niels Lohmann |
| miniaudio | 0.11.26 | `vendor/miniaudio` | Public domain (Unlicense) or MIT No Attribution, at your option | Copyright 2026 David Reid |
| Wuffs (trimmed to the image decoders) | v0.4 | `vendor/wuffs`, license in `vendor/wuffs/LICENSE` | Apache-2.0 or MIT, at your option | Copyright 2023 The Wuffs Authors |
| xxHash | 0.8.3 | `vendor/hash/xxhash`, license in `vendor/hash/xxhash/LICENSE` | BSD-2-Clause | Copyright (c) 2012-2021 Yann Collet |
| SHA-256 implementation (jb55/sha256.c) | - | `vendor/hash/sha256`, notice in `vendor/hash/sha256/LICENSE` | Public domain | Igor Pavlov, 2010-06-11 |
| SHA-1 implementation (clibs/sha1) | - | `vendor/hash/sha1` | Public domain (stated in the source header) | Steve Reid |
| rotate-bits.h | - | `vendor/hash/rotate-bits`, license in `vendor/hash/rotate-bits/LICENSE.md` | MIT | Copyright (c) 2021 William Casarin |
| subprocess.h (sheredom) | - | `vendor/sheredom` | Unlicense (public domain) | sheredom (public-domain dedication in the file) |

`scripts/sync_vendor.py` records the upstream source of each vendored file.

## 2. Third-party code inside source files (not in `vendor/`)

These come from upstream llama.cpp and keep their original notices in the files.

| Where | What | License | Copyright |
|---|---|---|---|
| `common/base64.hpp` | base64 encoder and decoder | Unlicense (public domain) | n/a (dedicated to the public domain) |
| `ggml/src/ggml-cpu/llamafile/sgemm.cpp` | tinyBLAS matrix multiplication from llamafile | MIT | Copyright 2024 Mozilla Foundation |
| `ggml/src/ggml-cpu/ops.cpp` | `rope_yarn`, based on LlamaYaRNScaledRotaryEmbedding.py | MIT | Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng |
| `src/llama-vocab.cpp` | adapted from ggllm.cpp (cmp-nct) | MIT | Copyright (c) 2023 cmp-nct |
| `src/llama-sampler.cpp` | Z-algorithm adapted from ivanyu/string-algorithms | Public domain (Unlicense) | ivanyu |
| `ggml/src/ggml-cpu/kleidiai/` | glue code for Arm KleidiAI (only built for Arm CPU builds with KleidiAI enabled) | MIT (SPDX in the files) | Copyright 2025-2026 Arm Limited and/or its affiliates |
| `ggml/src/ggml-sycl/` | SYCL backend (only built with SYCL enabled) | MIT; 35 of the files also carry a "Part of the LLVM Project" notice under Apache-2.0 WITH LLVM-exception | Copyright (C) 2024-2026 Intel Corporation; Copyright (C) 2025 Codeplay Software Ltd. (in `quantize.hpp`) |
| `ggml/src/ggml-openvino/` | OpenVINO backend (only built with OpenVINO enabled) | Apache-2.0 | Copyright (C) 2018-2026 Intel Corporation |
| `examples/sycl/` | SYCL example scripts | MIT | Copyright (C) 2024-2026 Intel Corporation |
| `examples/llama.android/gradlew` | Gradle wrapper script (Android example, not built in the server) | Apache-2.0 | the original authors, 2015 |
| `tools/mtmd/legacy-models/minicpmv-convert-image-encoder-to-gguf.py` | conversion script (not built in the server) | Apache-2.0 | Copyright 2024 Google AI and The HuggingFace Team |

## 3. Fetched at build time (not stored in this repository)

None of these is fetched by a default build except where noted. The licenses are the
projects' published terms and apply to whichever of them a given build pulls in.

| Component | Used when | Source | License |
|---|---|---|---|
| NVIDIA CCCL | CUDA builds that set `GGML_CUDA_CCCL_VERSION` | `ggml/src/ggml-cuda/CMakeLists.txt` | Apache-2.0; libcu++ is Apache-2.0 WITH LLVM-exception (see the CCCL LICENSE) |
| BoringSSL 0.20261208.0 | HTTPS in cpp-httplib, only when selected (`LLAMA_BUILD_BORINGSSL`) | `vendor/cpp-httplib/CMakeLists.txt` | Apache-2.0 and ISC, per the LICENSE file of the fetched release |
| LibreSSL 4.4.1 | HTTPS in cpp-httplib, only when selected (`LLAMA_BUILD_LIBRESSL`) | `vendor/cpp-httplib/CMakeLists.txt` | ISC, OpenSSL and SSLeay licenses |
| OpenSSL (system library) | HTTPS, `LLAMA_OPENSSL=ON` is the default; linked dynamically, not redistributed | the build host | Apache-2.0 (OpenSSL 3) |
| KleidiAI | Arm CPU builds with `GGML_CPU_KLEIDIAI` (OFF by default) | `ggml/src/ggml-cpu/CMakeLists.txt` | Apache-2.0 and BSD-3-Clause (see its `LICENSES` directory) |
| llguidance | only with `LLAMA_LLGUIDANCE=ON` (OFF by default) | `common/CMakeLists.txt` | MIT |
| ZenDNN | AMD builds with ZenDNN enabled | `ggml/src/ggml-zendnn/CMakeLists.txt` | Apache-2.0 |
| llama-connect (prebuilt binary) | only with `LLAMA_CONNECT=ON` (OFF by default) | `tools/connect/CMakeLists.txt` | MIT |

## 4. Redistributed with some binary packages

Binary packages that bundle the NVIDIA CUDA runtime libraries (`cudart`, `cuBLAS`,
`cuBLASLt`) redistribute them unmodified under the
[NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html). The source
tree does not contain them.

## 5. Python tooling (in the source, not part of the binaries)

Used by the conversion scripts, benchmarks and tests. They are installed by the user with
pip, not distributed in this repository or in the binaries. Licenses are the projects' own.
`PySide6` is only needed for the optional GUI extra of `gguf-py` and is LGPL-3.0 or
GPL-2.0/3.0 or commercial; it is never bundled.

| Package | License |
|---|---|
| accelerate | Apache-2.0 |
| Appium-Python-Client | Apache-2.0 |
| attrs | MIT |
| certifi | MPL-2.0 |
| cffi | MIT |
| datasets | Apache-2.0 |
| exceptiongroup | MIT |
| filelock | Unlicense |
| GitPython | BSD-3-Clause |
| h11 | MIT |
| huggingface-hub | Apache-2.0 |
| idna | BSD-3-Clause |
| iniconfig | MIT |
| jinja2 | BSD-3-Clause |
| matplotlib | PSF-based (matplotlib license) |
| numpy | BSD-3-Clause |
| openai | Apache-2.0 |
| outcome | MIT OR Apache-2.0 |
| packaging | Apache-2.0 OR BSD-2-Clause |
| pandas | BSD-3-Clause |
| pillow | MIT-CMU (HPND) |
| pluggy | MIT |
| poetry-core | MIT |
| prometheus-client | Apache-2.0 |
| protobuf | BSD-3-Clause |
| PySide6 | LGPL-3.0 OR GPL-2.0/3.0 OR commercial |
| PySocks | BSD-3-Clause |
| pytest | MIT |
| pytest-xdist | MIT |
| pyyaml | MIT |
| requests | Apache-2.0 |
| seaborn | BSD-3-Clause |
| selenium | Apache-2.0 |
| sentencepiece | Apache-2.0 |
| sentence-transformers | Apache-2.0 |
| sniffio | MIT OR Apache-2.0 |
| sortedcontainers | Apache-2.0 |
| tabulate | MIT |
| tomli | MIT |
| torch | BSD-3-Clause |
| torchvision | BSD-3-Clause |
| tqdm | MPL-2.0 AND MIT |
| transformers | Apache-2.0 |
| trio | MIT OR Apache-2.0 |
| trio-websocket | MIT |
| typer | MIT |
| typing_extensions | PSF-2.0 |
| urllib3 | MIT |
| websocket-client | Apache-2.0 |
| websockets | BSD-3-Clause |
| wget | Unlicense |
| wsproto | MIT |

## 6. Data files inherited from llama.cpp

- `models/ggml-vocab-*.gguf` (19 files): tokenizer vocabularies of third-party models, used by
  the tests. They contain no tensors, so no model weights. Each vocabulary remains subject to
  the terms of the model it comes from.
- `models/templates/` (86 chat templates): chat templates of third-party models, fetched from
  their Hugging Face repositories with `scripts/get_chat_template.py` (see
  `models/templates/README.md`). Each remains subject to the terms of its source model.
- Test and documentation assets (`tools/mtmd/test-1.jpeg`, `tools/mtmd/test-2.mp3`,
  `tools/mtmd/tests/`, `media/`, `docs/`, the Android example icons): inherited from llama.cpp.
  We have not reviewed their provenance individually.
## 7. Not included in this release

- The chat web UI and its npm packages, including `@ggml-org/llama-brand`
  (CC-BY-NC-4.0 AND MIT AND OFL-1.1), are not in this repository or in the binaries.
  The default build embeds no web UI (`LLAMA_USE_PREBUILT_UI=OFF`).
- The HyperFlare engine is a separate, signed download that the agent fetches. It is
  governed by its own license, see https://github.com/NVIDIA/hyperflare-inference, and is
  not part of this repository or of the binaries.
- Model weights are fetched at run time from Hugging Face and are governed by the license
  of each model. None is distributed here.

## 8. License texts

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0.txt (the full text is also in
`vendor/wuffs/LICENSE`). Apache-2.0 WITH LLVM-exception:
https://llvm.org/LICENSE.txt. BSD-2-Clause (xxHash): `vendor/hash/xxhash/LICENSE`.

### MIT License

Applies to the components marked MIT above, each with the copyright notice listed for it.

```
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

### The Unlicense

Applies to `common/base64.hpp`, `vendor/sheredom/subprocess.h` and, as one of two
alternatives, `vendor/miniaudio/miniaudio.h`.

```
This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or
distribute this software, either in source code form or as a compiled
binary, for any purpose, commercial or non-commercial, and by any
means.

In jurisdictions that recognize copyright laws, the author or authors
of this software dedicate any and all copyright interest in the
software to the public domain. We make this dedication for the benefit
of the public at large and to the detriment of our heirs and
successors. We intend this dedication to be an overt act of
relinquishment in perpetuity of all present and future rights to this
software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <https://unlicense.org>
```

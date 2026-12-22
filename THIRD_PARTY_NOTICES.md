# Third-party notices

HyperFlare-Server is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and is
licensed under the MIT License, see [LICENSE](LICENSE):

    Copyright (c) 2023-2026 The ggml authors
    Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

`gguf-py/` carries its own MIT license (`gguf-py/LICENSE`, Copyright (c) 2023 Georgi Gerganov).
The C++, CUDA and Python source files that NVIDIA added or modified carry an NVIDIA copyright
notice and `SPDX-License-Identifier: MIT`. Files inherited from llama.cpp keep their upstream
notices.

The server binaries (`llama-server` and its libraries) are built from this source tree and
contain the vendored libraries and adapted code listed in the first section. Optional build
features can fetch further components; those are listed separately. Python packages, test
data and documentation assets are used only for model conversion, benchmarking or testing and
are not part of the binaries. Model weights, the HyperFlare engine and the chat web UI are not
part of this repository or of the binaries.

## Components in the server binaries

### Vendored libraries (`vendor/`)

| Component | Version | Location | License | Copyright notice |
|---|---|---|---|---|
| cpp-httplib | 0.70.0 | `vendor/cpp-httplib`, license in `vendor/cpp-httplib/LICENSE` | MIT | Copyright (c) 2017 yhirose (LICENSE); Copyright (c) 2026 Yuji Hirose (`httplib.h`) |
| nlohmann/json | 3.12.0 | `vendor/nlohmann`, license in `licenses/LICENSE-jsonhpp` | MIT | Copyright (c) 2013-2025 Niels Lohmann |
| miniaudio | 0.11.26 | `vendor/miniaudio`, license at the end of `miniaudio.h` | Public domain (Unlicense) or MIT No Attribution, at your option | Copyright 2026 David Reid |
| Wuffs, trimmed to the image decoders | v0.4 | `vendor/wuffs`, license in `vendor/wuffs/LICENSE` | Apache-2.0 or MIT, at your option | Copyright 2023 The Wuffs Authors (LICENSE); Copyright 2017 The Wuffs Authors (`wuffs-v0.4.c`) |
| xxHash | 0.8.3 | `vendor/hash/xxhash`, license in `vendor/hash/xxhash/LICENSE` | BSD-2-Clause | Copyright (c) 2012-2021 Yann Collet (LICENSE); Copyright (C) 2012-2023 Yann Collet (sources) |
| SHA-256 (jb55/sha256.c) | - | `vendor/hash/sha256`, notice in `vendor/hash/sha256/LICENSE` | Public domain | Igor Pavlov, 2010-06-11; based on public domain code from Wei Dai's Crypto++ library |
| SHA-1 (clibs/sha1) | - | `vendor/hash/sha1` | Public domain (stated in the source) | Steve Reid |
| rotate-bits.h | - | `vendor/hash/rotate-bits`, license in `vendor/hash/rotate-bits/LICENSE.md` | MIT | Copyright (c) 2021 William Casarin |
| subprocess.h | - | `vendor/sheredom` | Unlicense (public domain) | sheredom; public-domain dedication in the file |

`scripts/sync_vendor.py` records where each vendored file comes from and applies small local
patches to some of them (xxHash, SHA-1, SHA-256).

### Code adapted into source files

These come from upstream llama.cpp and keep their original notices in the files.

| Where | What | License | Copyright notice | In the default server build |
|---|---|---|---|---|
| `common/base64.hpp` | base64 encoder and decoder | Unlicense (public domain) | public-domain dedication in the file | Yes |
| `ggml/src/ggml-cpu/llamafile/sgemm.cpp` | tinyBLAS matrix multiplication from llamafile | MIT | Copyright 2024 Mozilla Foundation | Yes, when `GGML_LLAMAFILE` is on (the default on supported CPUs) |
| `ggml/src/ggml-cpu/ops.cpp` | `rope_yarn`, based on LlamaYaRNScaledRotaryEmbedding.py | MIT | Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng | Yes |
| `src/llama-vocab.cpp` | code adapted from ggllm.cpp | MIT | Copyright (c) 2023 cmp-nct | Yes |
| `src/llama-sampler.cpp` | Z-algorithm adapted from ivanyu/string-algorithms | Public domain (Unlicense) | ivanyu | Yes |
| `ggml/src/ggml-cpu/kleidiai/` | glue code for Arm KleidiAI | MIT | Copyright 2025-2026 Arm Limited and/or its affiliates | No, only with `GGML_CPU_KLEIDIAI` |
| `ggml/src/ggml-sycl/` | SYCL backend | MIT; 35 files also carry a "Part of the LLVM Project" notice under Apache-2.0 WITH LLVM-exception | Copyright (C) 2024-2026 Intel Corporation; Copyright (C) 2025 Codeplay Software Ltd. (`quantize.hpp`) | No, only with `GGML_SYCL` |
| `ggml/src/ggml-openvino/` | OpenVINO backend | Apache-2.0 | Copyright (C) 2018-2026 Intel Corporation | No, only with `GGML_OPENVINO` |
| `examples/sycl/` | SYCL example scripts | MIT | Copyright (C) 2024-2026 Intel Corporation | No |
| `examples/llama.android/gradlew` | Gradle wrapper script | Apache-2.0 | Copyright 2015 the original author or authors | No |
| `tools/mtmd/legacy-models/minicpmv-convert-image-encoder-to-gguf.py` | conversion script | Apache-2.0 | Copyright 2024 Google AI and The HuggingFace Team | No |

## Optional components fetched at build time

None of these is stored in this repository or fetched by a default build. Each is fetched only
when the listed option is set, and it keeps its own license. The license column describes the
project's published license files; check the fetched release when you enable one.

| Component | Fetched when | Declared in | License |
|---|---|---|---|
| BoringSSL 0.20261208.0 | `LLAMA_BUILD_BORINGSSL` (not set by default; the CI workflows in `.github/workflows` set it) | `vendor/cpp-httplib/CMakeLists.txt` | Apache-2.0 and ISC, per its LICENSE file |
| LibreSSL 4.4.1 | `LLAMA_BUILD_LIBRESSL` | `vendor/cpp-httplib/CMakeLists.txt` | ISC, OpenSSL and SSLeay licenses, per its COPYING file |
| NVIDIA CCCL | CUDA builds that set `GGML_CUDA_CCCL_VERSION` | `ggml/src/ggml-cuda/CMakeLists.txt` | Apache-2.0; libcu++ is Apache-2.0 WITH LLVM-exception |
| KleidiAI | `GGML_CPU_KLEIDIAI` | `ggml/src/ggml-cpu/CMakeLists.txt` | Apache-2.0 and BSD-3-Clause (its `LICENSES` directory) |
| llguidance | `LLAMA_LLGUIDANCE` | `common/CMakeLists.txt` | MIT |
| ZenDNN | `GGML_ZENDNN` | `ggml/src/ggml-zendnn/CMakeLists.txt` | Apache-2.0 |
| LLVM OpenMP 22.1.8 | `GGML_OPENMP_FETCH` (Windows builds with Clang) | `ggml/src/CMakeLists.txt` | LLVM license (Apache-2.0 WITH LLVM-exception), per its LICENSE.TXT |
| Qualcomm Adreno OpenCL kernel library 0.0.15 (prebuilt) | `GGML_OPENCL` on Windows ARM64; once OpenCL is enabled the library is fetched by default | `ggml/src/ggml-opencl/CMakeLists.txt` | Qualcomm's terms in the `license.txt` that comes with the download |
| llama-connect (prebuilt) | `LLAMA_CONNECT` | `tools/connect/CMakeLists.txt` | MIT |

The `llama` application target embeds the license texts registered through
`cmake/license.cmake` (llama.cpp, cpp-httplib, Wuffs, nlohmann/json and, when they are used,
BoringSSL, LibreSSL, LLVM OpenMP and the Adreno kernel library).

## External runtime libraries

| Library | Terms and use |
|---|---|
| NVIDIA CUDA driver | Installed separately with the NVIDIA driver and loaded at run time; not bundled. |
| NVIDIA CUDA runtime, cuBLAS, cuBLASLt | CUDA builds link the CUDA runtime (statically by default) and cuBLAS and cuBLASLt. Binary packages that bundle these NVIDIA libraries redistribute them unmodified under the [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html). |
| Microsoft Visual C++ runtime (`vcruntime140`, `msvcp140`, and `vcomp140` for OpenMP) | Windows binaries built with MSVC depend on it. It is installed with the Microsoft Visual C++ Redistributable and is not bundled. |
| OpenSSL (system library) | Used for HTTPS when `LLAMA_OPENSSL` (on by default) finds it at build time; linked dynamically from the system and not bundled. OpenSSL 3 is Apache-2.0. |

## Python tooling

The conversion scripts, benchmarks and tests declare Python dependencies in
`requirements.txt`, `requirements/*.txt`, `pyproject.toml`, `gguf-py/pyproject.toml` and the
`requirements.txt` files of individual tools and examples. Users install these packages from
their own distributions. They keep their own license terms and are not included in this
repository or in the binaries.

## Test data and documentation assets

- `models/ggml-vocab-*.gguf` (19 files): tokenizer vocabularies of third-party models, used by
  the tests. They contain no tensors, so no model weights. Each remains subject to the terms of
  the model it comes from.
- `models/templates/` (86 chat templates): chat templates of third-party models, fetched from
  their Hugging Face repositories with `scripts/get_chat_template.py` (see
  `models/templates/README.md`). Each remains subject to the terms of its source model.
- Test and documentation assets inherited from llama.cpp, such as `tools/mtmd/test-1.jpeg`,
  `tools/mtmd/test-2.mp3`, `tools/mtmd/tests/`, `media/`, the images under `docs/` and the
  Android example icons. Their provenance has not been reviewed individually.

None of these is included in the binaries.

## Not included

- The chat web UI and its npm packages, including `@ggml-org/llama-brand`
  (CC-BY-NC-4.0 AND MIT AND OFL-1.1). The default build embeds no web UI
  (`LLAMA_BUILD_UI` and `LLAMA_USE_PREBUILT_UI` are off).
- The HyperFlare engine. It is a separate download that the agent fetches; the catalog pins its
  SHA-256. It is licensed under Apache-2.0, see
  [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference), whose
  third-party notices cover its own dependencies.
- Model weights. They are fetched at run time from Hugging Face and are governed by the license
  of each model.

## License texts

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0.txt (the full text is also in
`vendor/wuffs/LICENSE`). Apache-2.0 WITH LLVM-exception: https://llvm.org/LICENSE.txt.
BSD-2-Clause: `vendor/hash/xxhash/LICENSE`.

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

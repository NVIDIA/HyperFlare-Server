# Third-party notices

HyperFlare-Server is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) and is
licensed under the MIT License, see [LICENSE](LICENSE):

    Copyright (c) 2023-2026 The ggml authors
    Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

`gguf-py/` carries its own MIT license (`gguf-py/LICENSE`, Copyright (c) 2023 Georgi Gerganov).
The C++ and Python source files that NVIDIA added or modified carry an NVIDIA copyright notice
and `SPDX-License-Identifier: MIT`. Files inherited from llama.cpp keep their upstream notices.

The server binaries (`llama-server` and its libraries) are built from this source tree. The
first section lists the third-party code they can contain. Optional build features can fetch
further components; those are listed separately. Python packages, test data and documentation
assets are used only for model conversion, benchmarking or testing and are not part of the
binaries. Model weights, the HyperFlare engine and the chat web UI are not part of this
repository or of the binaries.

## Components in the server binaries

### Vendored libraries (`vendor/`)

| Component | Version | Location | License | Copyright notice |
|---|---|---|---|---|
| cpp-httplib | 0.70.0 | `vendor/cpp-httplib`, license in `vendor/cpp-httplib/LICENSE` | MIT | Copyright (c) 2017 yhirose (LICENSE); Copyright (c) 2026 Yuji Hirose (`httplib.h`) |
| nlohmann/json | 3.12.0, with a local patch (`vendor/nlohmann/json-deep-nesting.patch`) | `vendor/nlohmann`, license in `licenses/LICENSE-jsonhpp` | MIT | Copyright (c) 2013-2025 Niels Lohmann; the file also carries SPDX-FileCopyrightText lines for 2016 - 2021 Evan Nemerson, 2018 The Abseil Authors, 2008 - 2009 Björn Hoehrmann and 2009 Florian Loitsch |
| miniaudio | 0.11.26 | `vendor/miniaudio`, license at the end of `miniaudio.h` | Public domain (Unlicense) or MIT No Attribution, at your option | Copyright 2026 David Reid |
| Wuffs, trimmed to the image decoders | 0.4.0-alpha.12+4048.20261020 | `vendor/wuffs`, license in `vendor/wuffs/LICENSE` | Apache-2.0 or MIT, at your option | Copyright 2023 The Wuffs Authors (LICENSE); Copyright 2017 The Wuffs Authors (`wuffs-v0.4.c`) |
| SHA-256 (jb55/sha256.c) | - | `vendor/hash/sha256`, notice in `vendor/hash/sha256/LICENSE` | Public domain | Igor Pavlov, 2010-06-11; based on public domain code from Wei Dai's Crypto++ library |
| rotate-bits.h (used by the SHA-256 code) | - | `vendor/hash/rotate-bits`, license in `vendor/hash/rotate-bits/LICENSE.md` | MIT | Copyright (c) 2021 William Casarin |
| xxHash | 0.8.3 | `vendor/hash/xxhash`, license in `vendor/hash/xxhash/LICENSE` | BSD-2-Clause | Copyright (c) 2012-2021 Yann Collet (LICENSE); Copyright (C) 2012-2023 Yann Collet (sources) |
| SHA-1 (clibs/sha1) | - | `vendor/hash/sha1` | Public domain (stated in the source) | Steve Reid |
| subprocess.h | - | `vendor/sheredom` | Unlicense (public domain) | sheredom; public-domain dedication in the file |

xxHash and SHA-1 are built into the same `vendor-hash` library as SHA-256; the server itself
only calls the SHA-256 function, and `examples/gguf-hash` uses the others.

`scripts/sync_vendor.py` records where each vendored file comes from and makes local changes:
it applies patches to nlohmann/json, xxHash, SHA-1 and SHA-256, trims Wuffs to the modules it
needs and generates `vendor/wuffs/wuffs-config.h`, and splits `httplib.h` into `httplib.h` and
`httplib.cpp`.

### Code adapted into source files and compiled into the server

These come from upstream llama.cpp. The files keep the notices or attributions shown here.

| Where | What | License | Copyright notice or attribution | In the default build |
|---|---|---|---|---|
| `common/base64.hpp` | base64 encoder and decoder | Unlicense (public domain) | public-domain dedication in the file | Yes |
| `ggml/src/ggml-cpu/llamafile/sgemm.cpp` | tinyBLAS matrix multiplication from llamafile | MIT | Copyright 2024 Mozilla Foundation | Yes (`GGML_LLAMAFILE` is on by default) |
| `ggml/src/ggml-cpu/vec.h` | vector math functions marked "adapted from arm limited optimized routine" | MIT OR Apache-2.0 WITH LLVM-exception (ARM-software/optimized-routines) | Copyright (c) 1999-2022, Arm Limited | Yes, on the CPU architectures that use them |
| `ggml/src/ggml-cpu/vec.h` | `exp_ps_sve`, borrowed from openvinotoolkit/openvino | Apache-2.0 | the OpenVINO authors (Intel Corporation) | Only in Arm SVE builds |
| `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/rope.cu`, `ggml/src/ggml-metal/kernels/rope.metal`, `ggml/src/ggml-opencl/kernels/rope.cl` | YaRN rotary embedding, based on LlamaYaRNScaledRotaryEmbedding.py | MIT | Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng | Yes (CPU; the CUDA, Metal and OpenCL files in those backends) |
| `tools/mtmd/mtmd-image.cpp` | Pillow-compatible image resampling, adapted from Pillow `src/libImaging/Resample.c`; one mode follows the int16 weights of torchvision | Pillow: MIT-CMU (HPND); PyTorch/torchvision: BSD-3-Clause | Copyright 1997-2011 by Secret Labs AB; Copyright 1995-2011 by Fredrik Lundh and contributors; Copyright 2010 by Jeffrey 'Alex' Clark and contributors | Yes |
| `tools/mtmd/mtmd-audio.cpp` | code copied from whisper.cpp | MIT | The ggml authors | Yes |
| `src/llama-vocab.cpp` | code adapted from ggllm.cpp | MIT | Copyright (c) 2023 https://github.com/cmp-nct; the project includes work Copyright (c) 2023 by Georgi Gerganov | Yes |
| `src/llama-sampler.cpp` | Z-algorithm adapted from ivanyu/string-algorithms | Public domain (Unlicense) | ivanyu | Yes |
| `src/llama-sampler.cpp` | DRY sampler, ported from KoboldCpp pull request 982 (original author: pi6am) | Distributed under the llama.cpp MIT license. KoboldCpp itself is AGPL-3.0; upstream llama.cpp pull request 9702 records the original author's permission to base this code on his implementation and credits him as co-author. | pi6am | Yes |
| `src/unicode-data.cpp` | tables generated from the Unicode Character Database (`scripts/gen-unicode-data.py`) | Unicode License v3 (Unicode-3.0) | Copyright Unicode, Inc. | Yes |
| CUB headers from the CUDA Toolkit | included by the CUDA backend (`mean.cu`, `sum.cu`, `ssm-scan.cu` and `vendors/cuda.h`) | BSD-3-Clause | Copyright (c) 2010-2011, Duane Merrill; Copyright (c) 2011-2023, NVIDIA CORPORATION | CUDA builds |

### Code in the source tree that the default server build does not compile

| Where | What | License | Copyright notice or attribution | Built when |
|---|---|---|---|---|
| `ggml/src/ggml-cpu/kleidiai/` | glue code for Arm KleidiAI | MIT | Copyright 2025 / 2025-2026 Arm Limited and/or its affiliates | `GGML_CPU_KLEIDIAI` |
| `ggml/src/ggml-sycl/`, `ggml/include/ggml-sycl.h` | SYCL backend | MIT; 35 files also carry a "Part of the LLVM Project" notice under Apache-2.0 WITH LLVM-exception | Copyright (C) 2024-2026 Intel Corporation; Copyright (C) 2025 Codeplay Software Ltd. (`quantize.hpp`, `quants.hpp`) | `GGML_SYCL` |
| `ggml/src/ggml-openvino/` | OpenVINO backend | 12 of the 129 files are Apache-2.0 (SPDX in the files); the others carry no header and fall under the llama.cpp MIT license | Copyright (C) 2018-2024 / 2018-2026 Intel Corporation (in those 12 files) | `GGML_OPENVINO` |
| `ggml/src/ggml-hexagon/htp/hmx-utils.h` | ported from haozixu/htp-ops-lib (`include/dsp/hmx_utils.h`) | The upstream repository publishes no license | haozixu | `GGML_HEXAGON` |
| `ggml/src/ggml-et/ggml-et.cpp` | code adapted from ainekko/et-platform | see the et-platform project | ainekko | `GGML_ET` |
| `examples/sycl/`, `scripts/install-oneapi.bat` | SYCL example and setup scripts | MIT | Copyright (C) 2024-2026 Intel Corporation | not compiled |
| `examples/llama.android/gradlew`, `examples/llama.android/gradle/wrapper/gradle-wrapper.jar` | Gradle wrapper script and binary | Apache-2.0 | Copyright 2015 the original author or authors (`gradlew`) | not compiled |
| `tools/mtmd/legacy-models/minicpmv-convert-image-encoder-to-gguf.py` | conversion script | Apache-2.0 | Copyright 2024 Google AI and The HuggingFace Team | not compiled |
| `gguf-py/gguf/vocab.py` | functions copied or adapted from Hugging Face Transformers | Apache-2.0 | The Hugging Face Transformers authors | not compiled (Python) |

## Optional components fetched at build time

None of these is stored in this repository or fetched by a default build. Each is fetched only
when the listed option is set, and it keeps its own license. The license column describes the
project's published license files; check the fetched release when you enable one.

| Component | Fetched when | Declared in | License |
|---|---|---|---|
| BoringSSL 0.20261208.0 | `LLAMA_BUILD_BORINGSSL` (not set by default; several CI workflows in `.github/workflows`, such as `build-cpu.yml`, `build-cuda-windows.yml` and `server.yml`, set it) | `vendor/cpp-httplib/CMakeLists.txt` | Apache-2.0, per its LICENSE file |
| LibreSSL 4.4.1 | `LLAMA_BUILD_LIBRESSL` | `vendor/cpp-httplib/CMakeLists.txt` | ISC, OpenSSL and SSLeay licenses, per its COPYING file |
| NVIDIA CCCL | CUDA builds that set `GGML_CUDA_CCCL_VERSION` | `ggml/src/ggml-cuda/CMakeLists.txt` | Thrust: Apache-2.0, with portions under the Boost Software License 1.0 and a BSD-style license; libcu++: Apache-2.0 WITH LLVM-exception, with legacy NCSA/MIT terms; CUB: BSD-3-Clause |
| KleidiAI | `GGML_CPU_KLEIDIAI` | `ggml/src/ggml-cpu/CMakeLists.txt` | Apache-2.0 and BSD-3-Clause (its `LICENSES` directory) |
| llguidance | `LLAMA_LLGUIDANCE` | `common/CMakeLists.txt` | MIT for llguidance; the static library also contains the Rust crates it depends on and the Rust standard library, each under its own license |
| ZenDNN | `GGML_ZENDNN` without `ZENDNN_ROOT` | `ggml/src/ggml-zendnn/CMakeLists.txt` | Apache-2.0 for ZenDNN; its build also fetches AOCL-DLP, oneDNN and LIBXSMM, whose licenses are not reviewed here |
| LLVM OpenMP 22.1.8 | `GGML_OPENMP_FETCH` (Windows builds with Clang); `libomp.dll` is copied next to the binaries | `ggml/src/CMakeLists.txt` | Apache-2.0 WITH LLVM-exception, with the legacy LLVM license (NCSA or MIT) terms in its LICENSE.TXT |
| Qualcomm Adreno OpenCL kernel library 0.0.15 (prebuilt) | `GGML_OPENCL` on Windows ARM64; once OpenCL is enabled the library is fetched by default | `ggml/src/ggml-opencl/CMakeLists.txt` | Qualcomm's terms in the `license.txt` that comes with the download |
| virglrenderer `venus_hw.h` | `GGML_VIRTGPU` | `ggml/src/ggml-virtgpu/CMakeLists.txt` | see the virglrenderer project (not reviewed here) |
| llama-connect (prebuilt, unpinned "latest" release) | `LLAMA_CONNECT` | `tools/connect/CMakeLists.txt` | MIT for llama-connect; the Rust crates it bundles are listed in its `THIRD_PARTY_LICENSES.txt` |
| Prebuilt chat web UI (`ggml-org/llama-ui` on Hugging Face) | `LLAMA_USE_PREBUILT_UI` | `ui/apps/chat/CMakeLists.txt`, `scripts/ui-assets.cmake` | Contains `@ggml-org/llama-brand` assets under CC-BY-NC-4.0 AND MIT AND OFL-1.1. Do not enable for this release. |

`llama-server` does not embed license texts. The separate `llama` application target embeds
the texts registered through `cmake/license.cmake`: llama.cpp, cpp-httplib, Wuffs,
nlohmann/json and, when used, BoringSSL, LibreSSL, LLVM OpenMP and the Adreno kernel library.

## External runtime libraries and programs

| Library or program | Terms and use |
|---|---|
| NVIDIA CUDA driver and NVML | Installed with the NVIDIA driver and loaded at run time; not bundled. |
| NVIDIA CUDA runtime, cuBLAS, cuBLASLt | CUDA builds link the CUDA runtime (statically by default) and cuBLAS and cuBLASLt. Binary packages that bundle these NVIDIA libraries redistribute them unmodified under the [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html). |
| NVIDIA NCCL | Linked in CUDA builds when it is found at build time (`GGML_CUDA_NCCL` is on by default); not bundled. |
| Microsoft Visual C++ runtime (`vcruntime140`, `msvcp140`, and `vcomp140` for OpenMP) | Windows binaries built with MSVC depend on it. It is installed with the Microsoft Visual C++ Redistributable and is not bundled. |
| GNU OpenMP (`libgomp`) | Linux builds with GCC link the system's OpenMP runtime (`GGML_OPENMP` is on by default); not bundled. |
| OpenSSL (system library) | Used for HTTPS when `LLAMA_OPENSSL` (on by default) finds it at build time; linked dynamically from the system and not bundled. OpenSSL 3 is Apache-2.0. |
| ffmpeg / ffprobe | Run as separate programs for video input if the user has them on `PATH`; not bundled or linked. The Dockerfiles in `.devops/` install ffmpeg into container images; those images are not part of this release. |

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
- `models/templates/` (86 chat templates): chat templates of third-party models. Most were
  fetched from their Hugging Face repositories with `scripts/get_chat_template.py` (see
  `models/templates/README.md`); two were written for llama.cpp and one was modified. Some carry
  their own notices, for example `unsloth-Apriel-1.5.jinja` ("Copyright 2025-present Unsloth.
  Apache 2.0 License.") and `HuggingFaceTB-SmolLM3-3B.jinja` and
  `unsloth-mistral-Devstral-Small-2507.jinja` ("Copyright 2025-present the Unsloth team").
  Each remains subject to the terms of its source model.
- `benches/dgx-spark/aime25_*`: benchmark results that contain AIME 2025 problem statements and
  outputs of the gpt-oss-120b model.
- Test and documentation assets inherited from llama.cpp, such as `tools/mtmd/test-1.jpeg`,
  `tools/mtmd/test-2.mp3`, `tools/mtmd/test-3.mp4`, `tools/mtmd/tests/`, `media/`, the images
  under `docs/` and the Android example icons. Their provenance has not been reviewed
  individually.

None of these is included in the binaries.

## Not included

- The chat web UI and its npm packages, including `@ggml-org/llama-brand`
  (CC-BY-NC-4.0 AND MIT AND OFL-1.1). The default build embeds no web UI
  (`LLAMA_BUILD_UI` and `LLAMA_USE_PREBUILT_UI` are off).
- The HyperFlare engine. The client (for example an agent) downloads it; `llama-server` never
  downloads it, and the catalog pins its SHA-256. It is licensed under Apache-2.0, see
  [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference), whose
  third-party notices cover its own dependencies.
- Model weights. They are fetched at run time from Hugging Face and are governed by the license
  of each model.

## License texts

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0.txt (the full text is also in
`vendor/wuffs/LICENSE`). Apache-2.0 WITH LLVM-exception: https://llvm.org/LICENSE.txt.
Unicode License v3: https://www.unicode.org/license.txt. MIT-CMU (Pillow):
https://github.com/python-pillow/Pillow/blob/main/LICENSE.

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

### BSD 2-Clause License

Applies to xxHash, with the copyright notice listed for it (full text in
`vendor/hash/xxhash/LICENSE`).

```
Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### BSD 3-Clause License

Applies to CUB and PyTorch/torchvision, each under its own copyright notice.

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### The Unlicense

Applies to `common/base64.hpp`, `vendor/sheredom/subprocess.h`, the Z-algorithm in
`src/llama-sampler.cpp` and, as one of two alternatives, `vendor/miniaudio/miniaudio.h`.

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

For more information, please refer to <http://unlicense.org>
```

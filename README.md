# HyperFlare-Server

<div align="center">

<b>llama-server as a router for external inference engines, driven by a model catalog</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

[llama.cpp upstream](https://github.com/ggml-org/llama.cpp) / [ggml](https://github.com/ggml-org/ggml) / [quick start](docs/external-engines/quickstart.md) / [API](docs/external-engines/api.md) / [design](docs/external-engines/design.md)

</div>

## What this project does

HyperFlare-Server is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). Its `llama-server` keeps everything upstream has and adds one thing: it can act as the single front door for an **external inference engine** (HyperFlare is the engine in the shipped catalog), and it can tell an app **what the machine it runs on is able to run**.

An agent or app (for example Hermes) uses it like this:

1. **Ask what fits this host.** `GET /models/catalog` returns the models whose recipes match this machine's OS, CPU architecture, GPU and memory, best recipe first. Add `?all=1` to see the ones that do not match and why.
2. **Get the file list.** `GET /models/catalog?model=...&assets=1` returns the engine package (URL, size, sha256, how to unpack it) and the checkpoint (Hugging Face repo at one pinned commit, file count, total bytes, manifest hash).
3. **Download it itself.** The app downloads, verifies and unpacks the files into its own cache. **The server never downloads anything.**
4. **Load.** `POST /models/load` with the engine folder and the checkpoint folder. The server checks the folders, starts the engine and waits until it answers.
5. **Chat.** `/v1/chat/completions` and the other OpenAI-compatible calls are proxied to the engine unchanged.
6. **Unload.** `POST /models/unload` stops the engine.

```mermaid
flowchart LR
  app["App / agent<br/>downloads, verifies, unpacks"] -->|catalog, load, chat| router["llama-server<br/>(router mode)"]
  router --> shim["tools/shim<br/>catalog + hardware match"]
  router -->|spawn, proxy /v1/*| engine["External engine<br/>(HyperFlare)"]
  app -->|files| cache[("engine + checkpoint folders")]
  engine -->|reads| cache
```

## What is new compared with upstream llama.cpp

| Area | Upstream llama.cpp | This project |
|---|---|---|
| Engines | `llama-server` runs GGUF models with ggml | Also starts an external engine from a catalog recipe and proxies its OpenAI-compatible API |
| Model discovery | You name a model or a file | `GET /models/catalog` lists what this host can run, with the best recipe first |
| Hardware match | None | Reads GPU vendor, device and subsystem ids from the OS (sysfs on Linux, DXGI and setupapi on Windows) and the memory budget, and matches them to recipes |
| Downloads | The server can download from Hugging Face | Off while a catalog is loaded: `POST /models` answers `409 downloads_disabled`. The app owns the transfer |
| Pinned inputs | Floating model files | Each checkpoint is pinned to a 40-character commit with exact file count, bytes and manifest hash; each engine package to a sha256 and a program hash |
| Adding a model, GPU or engine | Code change | A catalog JSON edit: `platforms`, `engines`, `packages`, `checkpoints`, `recipes` |
| Chat UI | Built-in web UI | Not included in this fork |

The new code lives in [`tools/shim/`](tools/shim) and is compiled into the existing `llama-server`. There is no new binary. Upstream files carry only small hooks (`tools/server/server-models.cpp`, `tools/server/server.cpp`, `common/arg.cpp`). **Without `--models-catalog` the router behaves as stock llama.cpp.**

### New endpoints and options

| Endpoint or option | Purpose |
|---|---|
| `GET /models/catalog` | Models and recipes that fit this host; `assets=1` adds the files to download |
| `GET /hardware` | GPUs, memory and OS as the server sees them |
| `POST /models/load` | Start an engine from `engine_dir` and `model_path` (`?wait=1` waits until ready) |
| `POST /models/unload`, `GET /models`, `GET /models/sse` | Stop, status, live status events |
| `--models-catalog PATH` | Catalog file; repeat to layer several, later files win |
| `--allowed-root PATH` | Confine `engine_dir` and `model_path` to these folders |

Full request and error reference: [docs/external-engines/api.md](docs/external-engines/api.md).

### What the server checks before it starts an engine

- Both folders are absolute, contain no `..`, exist, and sit under `--allowed-root` when it is set (links are resolved first).
- The engine program path, command line and flags come from the catalog, never from the request.
- The engine program matches the `exe_sha256` the catalog pins; otherwise `409 engine_hash_mismatch`.
- The required checkpoint files exist with the catalog's sizes; otherwise `409 assets_incomplete`.
- An API key (`--api-key`) protects `/models/load`.

The server does not verify the rest of the checkpoint; the app must, before it passes a folder. See the [trust model](docs/external-engines/design.md#5-trust-model).

### Shipped catalog

[`tools/shim/catalogs/catalog.flare.json`](tools/shim/catalogs/catalog.flare.json) describes the HyperFlare engine for Linux and Windows (x86_64 and arm64) with these models:

| Model | Recipes |
|---|---|
| `qwen4-35b-a3b` | `hyperflare-gb202-tp1`, `hyperflare-gb10` |
| `nemotron-3.6-bolt-74b-a12b` | `hyperflare-gb202-tp1`, `hyperflare-gb10` |
| `qwen3.8-flash-next` | `hyperflare-gb202-tp1`, `hyperflare-gb10` |
| `deepseek-v4.1-flash` | `hyperflare-gb300` |
| `amazon-ergo` | `hyperflare-gb300` |

Platforms in the catalog: `gb10`, `gb202` and `gb300`. Today the catalog covers NVIDIA hardware and one engine only. Adding another vendor or engine is a catalog change, not a code change.

## Quick start

Build, start the router with the catalog, then ask it what this host can run:

```sh
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -t llama-server

build/bin/llama-server --models-catalog tools/shim/catalogs/catalog.flare.json --host 127.0.0.1 --port 8080

curl http://127.0.0.1:8080/models/catalog
```

Downloading the files, loading a model and chatting are covered step by step in the [quick start](docs/external-engines/quickstart.md).

## Tests and tools

Scripts and tests are in [`EXTERNAL/`](EXTERNAL/README.md). Run them from the repository root.

- `EXTERNAL/tests/catalog_api_test.py` and `edge_api_test.py` run the catalog and load endpoints against a fake engine, with no GPU.
- `EXTERNAL/tests/flare_e2e_test.py` runs the real engine through the router: load, chat, unload.
- `EXTERNAL/scripts/pin_assets.py` and `verify_catalog.py` pin and check the catalog's engine and checkpoint hashes.

## Status and limits

- Not every recipe in the catalog has been run end to end; the design notes list what was and was not covered.
- The recipes' arguments carry the engine's first-use publisher approval flags. Showing the publisher license to the user before the first start is left to the app.
- A reload after a server restart needs the folders again.

More detail: [design notes](docs/external-engines/design.md#7-not-covered).

## Upstream llama.cpp

Everything below is upstream llama.cpp documentation, kept because this fork still builds and runs the same tools. Where it describes installing `llama.cpp` with the installer scripts, Docker or release binaries, that installs the upstream project, not this one; to run this project, build it from source as above.

### Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

### Quick start (upstream)

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

### Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

This project is currently not accepting contributions.

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

## Notice and disclaimer

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

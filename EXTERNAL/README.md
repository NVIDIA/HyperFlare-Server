# External-engine scripts and tests

Tools for the HyperFlare catalog (`tools/shim/catalogs/catalog.flare.json`) and tests for the external-engine router. Docs are in [docs/external-engines](../docs/external-engines/quickstart.md). Run everything from the repository root. The Python scripts need only the standard library.

## Scripts

| Script | What it does | Network |
|---|---|---|
| `scripts/pin_assets.py CATALOG.json` | Pins each recipe's Hugging Face repo to a commit, writes the checkpoint totals, manifest hash and required files, and computes each engine package's `exe_sha256`. Rewrites the catalog in place. `HF_TOKEN` is used for private or gated repos. | yes |
| `scripts/verify_catalog.py CATALOG.json [--no-engines] [--no-checkpoints]` | Read-only check of every pin: engine archives (size, sha256, program sha256) and checkpoints (file count, bytes, manifest hash, required and extra files). Sends no token. | yes |
| `scripts/sync_gpu_platforms.py NAMING_RS` | Rewrites the catalog's `platforms` table (platform id to PCI ids) from Flare's `naming.rs`. | no |

## Tests

| Test | What it covers | Needs |
|---|---|---|
| `tests/catalog_api_test.py LLAMA_SERVER [PORT]` | Catalog and load endpoints with a fake engine and fake checkpoint; checks on the real catalog | a `llama-server` build |
| `tests/edge_api_test.py LLAMA_SERVER [PORT]` | API keys, request validation, concurrent loads, `--models-max` eviction, crashing engine, bad timeouts | a `llama-server` build |
| `tests/api_test.py LLAMA_SERVER [PORT]` | Router management API with a real GGUF model (`ggml-org/gemma-3-270m-GGUF`) and the fake engine | a build with HTTPS, internet access |
| `tests/flare_e2e_test.py LLAMA_SERVER FLARE_BIN_DIR CHECKPOINT_DIR [PORT]` | Real HyperFlare through the router: load, chat, unload | a GB202 GPU, the unpacked Flare package, the Qwen4 gb202 checkpoint at the catalog's commit |
| `tests/gpu_select_test.cpp` | GPU selection and memory pool rules on synthetic hosts | a C++17 compiler and a built tree; the build line is at the top of the file |

Each test prints one `PASS` or `FAIL` line per check and a total, and exits non-zero on a failure.

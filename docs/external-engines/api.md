# llama-server router API for catalog, load, unload and status

New here? Start with the [quick start](quickstart.md). This lists every HTTP endpoint a client uses to run models through llama-server in router mode, including external engines such as HyperFlare.

**Who does what.** The calling app (the agent) downloads, verifies and unpacks the engine and the checkpoint. llama-server never downloads, hashes, unpacks, moves, copies or deletes them. The server tells the agent what a model needs (`GET /models/catalog`), and the agent hands the two folders to `POST /models/load`. The server checks that the files are there and starts the engine.

- **Implemented** means it exists in the code on this branch and was run (see section 7).
- **Catalog endpoints** (`/models/catalog` and the recipe form of `/models/load`) exist only when the server starts with `--models-catalog`. Without it they answer 404 and the router behaves as stock llama.cpp.
- **Flare only.** The shipped catalog (`catalog.flare.json`) holds HyperFlare recipes only. The llama.cpp recipes, the engine and package endpoints and the server-side download code were removed from the catalog layer.

Router mode: `llama-server --models-dir DIR`, `--models-preset FILE.ini`, or the model cache. Single-model mode (`-m`) has no `/models/load`, `/models/unload` or model management.

## 1. Conventions

| Topic | Rule |
|---|---|
| Base URL | `http://HOST:PORT` (default port 8080) |
| Auth | If the server runs with an API key, send `Authorization: Bearer KEY`. `/health` and `/v1/health` are public. |
| Bodies | JSON, `Content-Type: application/json` |
| Success | HTTP 200. Management calls return `{"success": true}` (the recipe form of load adds fields, see below). |
| Errors | `{"error": {"code": N, "message": "...", "type": "..."}}`. Types: `invalid_request_error` (400), `authentication_error` (401), `not_found_error` (404), `server_error` (500), `unavailable_error` (503), plus the catalog types in section 4. |
| Model name | The `id` field in `GET /models`, used as `model` in requests. |
| Router vs child | The router answers management calls itself. Inference calls are proxied to the process that serves the model named in the request. |

## 2. Task to endpoint

| Task | Endpoint | State |
|---|---|---|
| Is the server up | `GET /health` | Implemented |
| Router info and settings | `GET /props` | Implemented |
| What does this host have (GPU, VRAM, RAM); optional, not part of the normal flow | `GET /hardware` | Implemented |
| Which models and recipes fit this host | `GET /models/catalog` | Implemented (needs `--models-catalog`) |
| Which files to download for one recipe (urls, sizes, sha256, unpack rule) | `GET /models/catalog?model=X&assets=1` | Implemented |
| Load a model from folders the agent downloaded | `POST /models/load` with `model`, `engine_dir`, `model_path` | Implemented |
| List models, status, running or not | `GET /models` | Implemented |
| Watch status live | `GET /models/sse` | Implemented |
| Unload a model | `POST /models/unload` | Implemented |
| Delete a cached (stock) model | `DELETE /models` | Implemented |
| Run inference | `POST /v1/chat/completions` and the other proxied routes | Implemented |
| Download an engine or a checkpoint | not the server's job: the agent downloads | Removed |
| `POST /models` while a catalog is loaded | answers 409 `downloads_disabled` | Disabled |
| `GET /engines`, `GET/POST/DELETE /packages` | gone (404) | Removed |

## 3. Implemented endpoints

### GET /health
Public. Returns 200 `{"status":"ok"}` when the router is up. This is the router's own health, not a model's.

### GET /props
Router response has `role: "router"`, `max_instances` (`--models-max`), `models_autoload`, `build_info`, and UI settings. `GET /props?model=NAME` is proxied to that model's child (loading it if autoload is on).

### GET /hardware
The host probe: what the router sees, used to match catalog recipes.
```json
{"os":"windows","arch":"x86_64","ram_mb":63126,
 "gpus":[{"name":"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
          "vendor":"0x10de","pci_device_id":"0x2bb4","subsystem_id":"0x204c10de",
          "pci_bus_id":"0000:01:00.0","vram_mb":97438,"usable_mb":97438,
          "dedicated_mb":97438,"shared_mb":32000,"free_vram_mb":0,
          "integrated":false,"source":"dxgi"}]}
```
- `vendor`, `pci_device_id`, `subsystem_id` and `pci_bus_id` come from the OS (sysfs on Linux, DXGI plus the graphics kernel thunks on Windows). A field the probe cannot fill is left out. On Windows the adapter's bus number carries the PCI domain in its high bits, and the probe splits it, so `pci_bus_id` has the same `domain:bus:device.function` form that ggml reports and the two entries for one GPU merge into one.
- `vram_mb` and `free_vram_mb` come from ggml when a GPU backend is loaded, else `vram_mb` is the DXGI dedicated memory. `free_vram_mb` is the value at startup, and is 0 when ggml has no GPU backend.
- `dedicated_mb` and `shared_mb` are the DXGI dedicated video memory and shared system memory (Windows only, 0 elsewhere).
- `integrated` is true when ggml reports an integrated GPU or the Windows adapter type says it shares host memory.
- `usable_mb` is what a recipe may claim on this GPU, and `vram_mb_min` in a recipe is compared with it. For a discrete GPU it equals `vram_mb`. For an integrated GPU it is the OS local video memory budget on Windows (`budget_mb`), otherwise the backend's total, which on Linux is the whole host RAM, otherwise the OS dedicated + shared figure. There is no percentage rule; the backend's total wins when it is lower than the budget. Do not size a model from the raw `vram_mb` of an integrated GPU on Linux: ggml reports host RAM there. See "Memory without a GPU backend" below for the measurements.
- `budget_mb` is the OS local video memory budget of the adapter (Windows, 0 elsewhere). `memory_source` says where `vram_mb` came from: `ggml` (backend), `dxgi` (OS) or `nvml` (NVIDIA driver). `gpu_backend` at the top is false when ggml lists no GPU device; the router then also logs a warning.
- Probed once per server run.

- **Which GPU a recipe is checked against.** A recipe's `vram_mb_min` is compared with the GPU it would run on, never with the best GPU of the whole host: among the GPUs its `requires.gpu` rule matches, or, when it has no `gpu` rule, among the discrete GPUs (an integrated GPU counts only when the host has no discrete one). `{gpus}` follows the same rule, so the engine gets the dGPU. A host with an RTX 5090 (32 GB) and an Intel iGPU on 64 GB of RAM (iGPU pool 51,200 MB) therefore has 32,000 MB for a recipe, not 51,200. The `reason` names the GPU it used: `needs 40000 MB VRAM, the matching GPU has 32000`. A `gpu` rule may also say `"integrated": true` (only iGPUs) or `false` (only dGPUs). A rule that names no `vendor`, `platform` or `name_regex` and has no `integrated` key skips integrated GPUs, so an iGPU is never counted by accident (for example `{"count": 2}` counts discrete GPUs only). The Flare `gb10` recipes set `"integrated": true`, because GB10 shares host memory; that depends on the probe flagging the GPU as integrated (ggml or the Windows adapter type), which is verified on the Windows GB10 system and on a Linux DGX Spark. There is no command-line option that picks another GPU for the catalog yet; the engine's own device selection (for example `CUDA_VISIBLE_DEVICES`) still applies to the engine process.

Real output from a GB10 system (Windows ARM64, CUDA build, 65,467 MB RAM): one GPU, `pci_bus_id` `000f:01:00.0`, `vram_mb` 112301, `usable_mb` 52374, `dedicated_mb` 63986, `shared_mb` 49083, `integrated` true.

### Memory without a GPU backend (measured 2026-12-17)

A router built without CUDA still sizes GPUs from the OS and the driver, so recipe filtering does not depend on the build. Compared on an GB10 system 128 GB (Windows ARM64) and a DGX Station (Windows ARM64), all numbers in MB:

| GPU | cudaMemGetInfo total (backend) | OS local budget | OS dedicated / shared | NVML total | What the CPU-only router reports |
|---|---|---|---|---|---|
| GB10 system 128 GB (integrated) | 112,301 | **112,301** | 63,986 / 49,083 | 64,000 (carve-out only) | 112,301 (the OS budget) |
| RTX PRO 6000 (discrete, WDDM) | 97,859 | 96,462 | 97,230 / 405,972 | 97,887 (97,230 without the driver reserve) | 97,230 (0.6% below CUDA) |
| GB300 (discrete, MCDM) | 256,401 | not listed by DXGI or the kernel enumeration | not listed | 256,703 | 256,703 (0.1% above CUDA), found through NVML |

- On an integrated GPU, CUDA's total is the OS local budget, to the MB: 63,986 dedicated + 48,315 shared budget. The shared part is not DXGI's 49,083 (75% of RAM) but 48,315, which Windows computes, so the probe asks Windows (`D3DKMTQueryVideoMemoryInfo`) instead of using a percentage. There is no 80% rule any more (it would have given 116,360 MB here, 4 GB too high): on this box carve-out + 80% of RAM would be 116,360 MB, 4 GB too high.
- On a discrete GPU the OS budget is not CUDA's total (it is 1.4% lower on the PRO 6000), so the router uses the dedicated memory, or NVML when the OS does not list the adapter (the GB300). CUDA's total is the driver's framebuffer size minus 28 MB (PRO 6000) or 302 MB (GB300); neither equals the driver's reserved figure (657 and 1,205 MB), so no exact formula was found for discrete GPUs.
- Linux integrated GPUs have no OS memory figure; the backend reports all host RAM (DGX Spark 124,607 MB) and that is used as is. Not measured against what CUDA lets a process allocate.
- A CPU-only router on both machines offers the same recipes as the CUDA build (Spark: the `gb10` recipes; Station: the `gb202` recipes). Test: `tests/gpu_select_test.cpp`.

### GET /models
Lists every model the router knows. `GET /models?reload=1` rescans the model directory, preset and cache first.

```json
{"object":"list","data":[{
  "id":"my-model","aliases":[],"tags":[],"object":"model","owned_by":"llamacpp",
  "status":{"value":"unloaded","args":[],"preset":"..."},
  "source":"cache","can_remove":true,"architecture":{...},
  "engine":"hyperflare","artifact":"org/repo"
}]}
```
- `status.value` is one of `downloading`, `incomplete`, `downloaded`, `unloaded`, `loading`, `loaded`, `sleeping`.
- `status.failed: true` and `status.exit_code` appear when the last run exited with an error.
- `source` is `cache`, `models_dir`, `preset` or `spawned`. `can_remove` is true only for `cache` models.
- `engine` and `artifact` appear only for an external-engine model.
- `memory`, `context_length`, `sidecars` and `incomplete_sidecars` appear when known. A running model also carries the info its child reported.
- `incomplete` entries are downloads that never finished. They have no instance.

**Status lifecycle:** `downloading -> downloaded -> unloaded -> loading -> loaded -> (sleeping) -> unloaded`. A failed run returns to `unloaded` with `failed: true`.


### POST /models  (stock download)
Without a catalog this is the stock llama.cpp call: it starts a Hugging Face GGUF download into the cache (`{"model":"repo[:tag]","sidecars":[...]}`).

**With a catalog loaded (`--models-catalog`) it is disabled**: every call answers 409 `downloads_disabled`, and the message points to `GET /models/catalog?model=NAME&assets=1` and `POST /models/load`. The agent downloads.

### POST /models/load
Two forms.

**Plain form** (stock): `{"model":"my-model"}` loads a model the router already lists (cache, models dir, preset).
- 404 if the model is unknown, 400 `model is already running` if it is up.
- Returns as soon as the load starts. Status goes `loading -> loaded`. Watch `GET /models/sse`, or poll `GET /models`.
- An INI-preset external engine is started from its `engine-cmd`. The router marks it `loaded` when its `engine-ready-path` (default `/health`) answers 200, and kills it if that takes longer than `engine-ready-timeout` (default 120 s).
- If `--models-max` is reached, the least recently used idle model is unloaded first.
- Loading is also automatic: a proxied request for an unloaded model loads it first. `?autoload=false` on the request turns that off, and `--no-models-autoload` turns it off globally.

**Recipe form** (with a catalog). Used when the model is a catalog model and the body has `recipe`, `engine`, `engine_dir`, `model_path`, `n_ctx`, `max_concurrency` or `ready_timeout_s`, or when the router does not know the model yet.
```json
{"model":"qwen4-35b-a3b",
 "engine_dir":"C:\\agent\\cache\\engine\\hyperflare-0.7.5",
 "model_path":"C:\\agent\\cache\\checkpoints\\Qwen4-35B-A3B-FLARE\\ca74a193",
 "recipe":"hyperflare-gb202-tp1",
 "max_concurrency":4,
 "ready_timeout_s":600}
```

| Field | Meaning |
|---|---|
| `model` | catalog model name (required) |
| `engine_dir` | absolute folder where the agent unpacked the engine package. The engine exe is `engine_dir` plus the catalog's relative `exe` (for Flare `flare/flare.exe`, so the folder holds a `flare` subfolder). |
| `model_path` | absolute folder holding the checkpoint files, in the layout of the repo (the repo downloaded whole, at the catalog's commit) |
| `recipe` | one recipe id; else the best compatible recipe. `engine` picks the best compatible recipe of that engine. |
| `n_ctx`, `max_concurrency` | limits; the recipe's `limits` in `GET /models/catalog` say which the engine supports and the cap. An unsupported or too-large value answers 400 `unsupported_parameter` or `invalid_request_error`. |
| `ready_timeout_s` | seconds the router waits for the engine's ready path before it stops the engine; 0 means no timeout. |

**Waiting.** Without `?wait=1` the call returns as soon as the engine process is started (status `loading`); watch `GET /models/sse` or poll `GET /models` for `loaded`, or just send the first request, which the router holds until the engine is ready. With `POST /models/load?wait=1` the call returns only when the model is `loaded`, and answers 504 `model_load_timeout` (engine stopped after `ready_timeout_s`) or 500 `model_load_failed` (engine exited; `message` has the exit code and `error.log_tail` the last lines it wrote) otherwise.

The response is `{"success":true,"model":"qwen4-35b-a3b","recipe":"hyperflare-gb202-tp1","engine":"hyperflare","ready_timeout_s":600}`.

**What the server checks, in this order.** No file is read, hashed or changed; only metadata is looked at.
1. `engine_dir` and `model_path` are absolute, contain no `..`, exist and are folders. Links are resolved first. With `--allowed-root PATH` (repeatable) both must be inside a root, compared component by component (case-insensitive on Windows), so a link that leaves a root is refused. Else 400 `path_not_allowed` or `path_not_found`.
2. The engine exe from the catalog exists inside `engine_dir` (400 `exe_not_found`; the exe path comes from the catalog, never from the request), and its sha256 equals the catalog's `exe_sha256` for this OS and architecture (409 `engine_hash_mismatch`; the file is read and hashed, about 40 MB for Flare, well under a second). A program that does not match is refused at that moment (see the limits under the trust model). An unreadable file (for example locked by a virus scanner) answers 409 `engine_unreadable`, which is worth a retry.
3. Every `required` file of the checkpoint (and every `extra` file) exists under `model_path` with the size the catalog lists (a stat only). The rest of the repo is not looked at. Else 409 `assets_incomplete` with a `missing` list.
4. The recipe is compatible with this host (400 `recipe_not_compatible`, the reason is in `message`).

Then the engine command from the catalog is rendered with `{exe}`, `{engine_dir}`, `{model_path}`, `{entry}`, `{model}`, `{version}`, `{gpus}`, `{state_dir}`, `{host}` and `{port}`, the recipe's `args` (same placeholders) are appended, and the router starts the engine on 127.0.0.1 and waits for its ready path. Checksums are the agent's job; the server trusts what the agent gives it.

**Reload.** A recipe-form load with only `{"model":"X"}` after a first load of X reuses that load's recipe, folders and limits (kept in memory for this server run). A field in the body overrides the remembered one. After a server restart the agent sends the folders again.

### POST /models/unload
```json
{"model":"my-model"}
```
- 400 `model is not running` if it is not up.
- `POST /models/unload?wait=1` returns only after the model has stopped.
- An external engine is terminated at once (it reads no exit command). A requested unload is not reported as a failure.

### DELETE /models
- `DELETE /models?model=NAME` deletes a cached (stock) model's files and returns `{"success":true}`. If the model is running it is stopped first, and an in-flight stock download is cancelled. A listed `incomplete` download is dropped instead.
- Only models with `source: "cache"` can be removed. A preset, `models_dir` or external-engine model returns 500 `model name=NAME is not removable (not from cache)`. An unknown model returns 500 `model name=NAME is not found`.
- `DELETE /models?model=NAME&sidecar=KIND` deletes one sidecar only and keeps the model. It is refused with 400 while the model is in use.
- Files the agent downloaded for a catalog model are the agent's: the server never deletes them.

### GET /models/sse
Server-sent events for status. Each event is JSON `{"model": "...", "event": "...", "data": {...}}`.

| `event` | When | `data` |
|---|---|---|
| `status_change` | a model changes status | `status`, plus `exit_code` on unload, `info` when loaded |
| `model_status` | a model instance starts | `status` |
| `download_progress`, `download_finished`, `download_failed` | stock (no catalog) Hugging Face downloads only | as in stock llama.cpp |
| `model_remove` | a model is deleted | none |
| `models_reload` | the list was rescanned (`model` is `*`) | none |

With a catalog the router starts no downloads, so the agent shows progress from its own downloader and uses this stream for `loading` and `loaded`.

### Inference (proxied)
The router reads `model` from the JSON body (or `?model=` on GET routes), loads that model if needed, and forwards the request to its child. The same routes work for llama-server children and external engines that speak the OpenAI API:

`POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/messages` (Anthropic), `/v1/rerank`, `/v1/audio/transcriptions`, `/v1/audio/speech`, `/tokenize`, `/detokenize`, `/apply-template`, `/infill`, `/slots`, `/lora-adapters`, `/metrics`.

`GET /v1/models` returns the same list as `GET /models`. Some routes (`/slots`, `/tokenize`, `/lora-adapters`) are llama-server features, and an external engine may not implement them. HyperFlare, for example, serves `/v1/models`, `/v1/chat/completions` (with streaming) and `/metrics`, and ignores the `model` field.

### Configuring an external engine (INI preset)
Used with `--models-preset FILE.ini`. A model section with these keys is served by an external program instead of a llama-server child:
```ini
[my-model]
engine = some-engine
engine-cmd = /opt/some-engine/run {artifact} --host {host} --port {port}
artifact = org/my-model
engine-ready-path = /health
engine-ready-timeout = 120
```
Placeholders in `engine-cmd`: `{port}`, `{host}`, `{name}`, `{artifact}`. The router picks the port and binds to 127.0.0.1. A section with `engine` set but no `engine-cmd` fails to load with a clear error.


## 4. Catalog endpoint, catalog file and errors

Start the router with one or more catalogs. Later files win per key, and recipes of one model name from different files are merged in file order. Model fields come from the first file that lists the model.
```sh
llama-server --models-catalog tools/shim/catalogs/catalog.flare.json --allowed-root D:\agent-cache --api-key KEY
```
Options: `--models-catalog PATH` (repeatable) and `--allowed-root PATH` (repeatable; when set, `engine_dir` and `model_path` must be under one of them). There is one shipped catalog, `tools/shim/catalogs/catalog.flare.json`; point `--models-catalog` at it.

The catalog is checked at start-up, and the server refuses to start on: an unsupported `schema`; a package file without a 64-hex `sha256`, or a url that is not `https://`; a package artifact without a 64-hex `exe_sha256`; a checkpoint `revision` that is not 40 hex characters; a checkpoint without integer `files` and `bytes` totals or a 64-hex `manifest_sha256`, or without `required` files; a required or extra file with a bad `sha256`, a negative or non-integer `size`, or an unsafe `path` (absolute or with `..`); an engine without `cmd`; a recipe naming an unknown engine or an unknown `checkpoint`.

### Catalog file layout
| Section | Content |
|---|---|
| `schema` | `1` |
| `platforms` | GPU platform id to PCI vendor and device ids (generated by `scripts/sync_gpu_platforms.py`) |
| `packages` | engine package: `version` and per OS and architecture `url`, `sha256`, `size`, `archive`, `exe`, `exe_sha256` (the sha256 of the program inside the archive; `scripts/pin_assets.py` computes it from the downloaded archive) |
| `engines` | `package`, `cmd` (template), `ready` `{type, path, timeout_s}`, `concurrency_args` and `ctx_args` (limit flag templates) |
| `checkpoints` | id to `{repo, revision (40 hex), track, files, bytes, manifest_sha256, required[{path, size, sha256}], extra[...]}`: the whole repo at one commit, as totals and a manifest hash, not as a list of every file (see below) |
| `models[].recipes[]` | `id`, `engine`, `package_min_version`, `requires` (os, arch, gpu, `vram_mb_min`, `ram_mb_min`), `args`, `limits`, `checkpoint` (id into `checkpoints`), optional `entry` (the checkpoint file the engine is started on, default `model.safetensors`; checked at start-up to be one of the checkpoint's files), optional `notes` |

### GET /models/catalog
Models and recipes that can run on this host, best recipe first. Query parameters:

| Parameter | Effect |
|---|---|
| `all=1` | list every recipe, including incompatible ones (`compatible: false` and a `reason`) |
| `vram_mb=N` | what-if: replace every GPU's VRAM with N for the match (it also clears `integrated`) |
| `model=NAME` | only that model |
| `recipe=ID` | only that recipe (with `model`) |
| `assets=1` | add the full file list per recipe (the plain list carries only totals, to stay small) |

Plain list:
```json
{"object":"list","sources":["catalog.flare.json"],
 "host":{"os":"windows","arch":"x86_64","gpus":[...]},
 "data":[{"name":"qwen4-35b-a3b","default_recipe":"hyperflare-gb202-tp1","recipes":[
   {"id":"hyperflare-gb202-tp1","engine":"hyperflare","compatible":true,
    "package":"hyperflare","package_version":"0.7.5",
    "limits":{"n_ctx":{"supported":false},"max_concurrency":{"supported":true,"max":4}},
    "assets":{"files":50,"bytes":35505519259}}]}]}
```
With `?model=qwen4-35b-a3b&recipe=hyperflare-gb202-tp1&assets=1` the recipe's `assets` also has:
```json
"engine":{"id":"engine:hyperflare@0.7.5","package":"hyperflare","version":"0.7.5",
  "files":[{"path":"flare-windows-amd64.zip",
            "url":"https://github.com/NVIDIA/hyperflare-inference/releases/download/v0.7.5/flare-windows-amd64.zip",
            "sha256":"b92e7a05...b133","size":54637876}],
  "expand":{"archive":"zip","exe":"flare/flare.exe","exe_sha256":"f15e1f71...a6c5"}},
"checkpoint":{"id":"checkpoint:qwen4-35b-a3b/hyperflare-gb202-tp1",
  "repo":"local-inference-lab/Qwen4-35B-A3B-FLARE","revision":"ca74a193ee3ed0865b37f628dd2852b529c5bdb4",
  "files":49,"bytes":35451665888,"manifest_sha256":"...",
  "required":[{"path":"model.safetensors",
               "url":"https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-FLARE/resolve/ca74a193.../model.safetensors",
               "size":1234,"sha256":"..."},
              {"path":"publisher.json","url":"...","size":392,"sha256":"..."}],
  "extra":[]}
```
- `engine` is the package artifact for this host's OS and architecture (null for a builtin engine). `expand` tells the agent how to unpack the archive into `engine_dir` and which relative path is the exe (`strip`, when present, removes leading path components like `tar --strip-components`).
- **The checkpoint is the whole repo at the frozen commit.** The agent downloads every file of `repo` at `revision` (except `*.md` and `.gitattributes`) into one folder. The catalog does not list each file; it pins the repo three ways, all exact because a commit cannot change:
  - `files` and `bytes`: the file count and the total size of the repo at that commit (the progress total for the UI, and a completeness check after the download);
  - `manifest_sha256`: the sha256 of the text made of one line `path<TAB>size<TAB>sha256` per repo file, sorted by path, each line ending in a newline. The agent builds the same text from the repo's tree listing at the commit (`GET https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1`: `size`, and the LFS `oid` as sha256; a file that is not in LFS is hashed after download) and compares. A match means the repo is what the catalog pinned; the agent then verifies each downloaded file against that listing;
  - `required`: the few files the server checks before a load (the recipe's `entry` and `publisher.json` when the repo has one), with size, sha256 and url (`https://huggingface.co/{repo}/resolve/{revision}/{path}`).
- `extra`: files from another repo that the agent adds to the same folder, each with its own `repo` and `revision` in the catalog (the url is derived from them). The server checks them too. Their sizes count in the recipe's `assets` totals; the repo's `files` and `bytes` do not include them.
- `engine.id` and `checkpoint.id` are stable cache keys for the agent; a new version or commit changes them.
- The agent should resume with `Range` on a `.part` file, verify each sha256, and unpack. It must keep the repo layout with real files: Flare rejects links that leave the folder, such as Windows junctions (hardlinks work).
- **Hugging Face cache.** The default HF cache is not usable as `model_path` as it is. Its snapshot folder (`models--ORG--REPO/snapshots/COMMIT/`) holds symlinks to `../../blobs/...`, and Flare 0.7.4 fails on them at "Verify core" with `open core payload: The system cannot find the path specified` (tested 2026-12-18 on Windows with file symlinks to the same bytes that run from a normal folder; the server's own size checks passed, Flare is what refuses). Use one of these instead:
  1. `huggingface-cli download REPO --revision COMMIT --local-dir DIR` (real files in `DIR`, plus a small `.cache` metadata folder; pass `DIR` as `model_path`). Same layout as the verified run, not tried with this command.
  2. A machine where the HF cache stores real files in the snapshot (Windows without symlink support). Not tested.
  3. The agent builds the folder from the cache snapshot with hardlinks (same drive, no extra disk) or copies, and passes that folder. Hardlinks are what the verified run used for the junction workaround.
  The server never creates, resolves into or copies such links: it only checks that `model_path` holds the required files at the catalog sizes. It does follow links when it stats, so a symlinked layout passes the server's check and fails in the engine; use real files.
- `limits`: `supported` says whether the engine has a flag for that limit, `default` the recipe's own value, `max` its cap.

Error types of the catalog layer:

| HTTP | `error.type` | Meaning | Extra fields |
|---|---|---|---|
| 400 | `invalid_request_error` | a missing, non-string or relative path, a bad number | |
| 400 | `path_not_allowed` | a path with `..`, or outside every `--allowed-root` | |
| 400 | `path_not_found` | `engine_dir` or `model_path` does not exist or is not a folder | |
| 400 | `exe_not_found` | the engine exe is not inside `engine_dir` | |
| 409 | `engine_hash_mismatch` | the engine exe in `engine_dir` is not the program the catalog pins | |
| 409 | `engine_unreadable` | the engine exe could not be read to check it | |
| 400 | `recipe_not_compatible` | no (or the named) recipe can run on this host | reason in `message` |
| 400 | `unsupported_parameter` | a limit the engine has no flag for, or above the recipe cap | |
| 404 | `not_found_error` | unknown catalog model or recipe | |
| 409 | `assets_incomplete` | a checkpoint file is missing or has another size | `missing`: relative paths |
| 409 | `downloads_disabled` | `POST /models` while a catalog is loaded | |
| 500 | `model_load_failed`, `model_load_timeout` | the engine exited, or was not ready in time (and was stopped) | |

**Trust model.** The server runs an executable found under a folder the caller names. Mitigations: the exe's relative path and the whole command line come from the catalog, not from the request; `--allowed-root` confines both folders; the API key protects the endpoint; and the server hashes the engine program and starts it only when its sha256 equals the catalog's `exe_sha256`, so a fake program in a folder the caller picked is refused (409 `engine_hash_mismatch`); an upper case pin in the catalog is accepted. Limits of that check: it covers the program file only, not other files in `engine_dir` such as libraries the program loads; the file could be replaced between the hash check and the start; and the pins are only as trustworthy as the catalog file, so protect it (owner-only write access). The server does not verify the checkpoint files; the agent does.

### Flare recipes in the shipped catalog
`catalog.flare.json` holds the HyperFlare recipes of the SOS release sheet. Recipes pass no tuning flags (context, batch, speculation) unless there is a reason.

| Model | Recipe | Hardware | Checkpoint repo (track) | Recipe args | `max_concurrency` cap |
|---|---|---|---|---|---|
| qwen3.8-flash-next | `hyperflare-gb202` | GB202 (RTX PRO), usable 90,000 MB or more | `local-inference-lab/Qwen3.8-Flash-Next-FLARE` (`gb202`) | `--embedding-table-storage ram` | none |
| qwen3.8-flash-next | `hyperflare-gb202-disk` | GB202, aarch64, usable 90,000 MB or more | same (`gb202`) | `--embedding-table-storage disk` | none |
| qwen3.8-flash-next | `hyperflare-gb10` | GB10 Spark (integrated), usable 90,000 MB or more | same (`gb10`) | none | none |
| qwen4-35b-a3b | `hyperflare-gb202-tp1` | GB202 | `local-inference-lab/Qwen4-35B-A3B-FLARE` (`gb202`) | none | 4 (Flare rejects 5 and above) |
| qwen4-35b-a3b | `hyperflare-gb10` | GB10 Spark, aarch64, usable 44,000 MB or more | `local-inference-lab/Qwen4-35B-A3B-NVFP4` (`gb10`) | none | none |
| deepseek-v4.1-flash | `hyperflare-gb300` | GB300 (DGX Station), Linux aarch64, usable 240,000 MB and 320,000 MB RAM | `local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE` (`gb300`) | `--embedding-table-storage ram` | none |

- Every recipe carries the publisher flags `--dangerously-approve-key 937c0143...a8c1 --dangerously-accept-publisher local-inference-lab`. No recipe sets `--memory-limit` or `--kv-cache-limit`, so Flare takes the memory it is given. Qwen4 `gb202` plans about 22 GiB of weights and a 71.6 GiB cache on a 95.6 GiB RTX PRO 6000; if the desktop or another process holds more than about 1 GB of that GPU, it fails with `CUDA_ERROR_OUT_OF_MEMORY` at "Allocate cache". Adding `--memory-limit 0.85` to the recipe's args gives a 59.3 GiB cache and avoids it.
- Checkpoint revisions are frozen: 5 checkpoints, 40-hex commit ids, exact repo totals and a manifest hash. `scripts/pin_assets.py` pins a recipe that names `artifact` (repo) and a branch or commit in `revision`, and removes both from the recipe afterwards. `HF_TOKEN` in the environment is used for a gated or private repo. The Qwen4 checkpoints are public: `local-inference-lab/Qwen4-35B-A3B-FLARE` at `ca74a193...` for `gb202` (49 files, 33.0 GiB) and `local-inference-lab/Qwen4-35B-A3B-NVFP4` at `1e1be683...` (the `gb10` branch) for `gb10` (322 files, 104.2 GiB: the whole repo, with every deployment; Flare alone fetches about 31.4 GiB for `gb10-tp1`).
- **One command, per-recipe inputs.** All recipes share the engine command below. What differs per recipe is `entry` and the checkpoint's files:
  - `model.safetensors` is the default `entry`. The Flash-Next `gb202` checkpoint is a single core named `qwen3.8-flash-next-tp1-c16-mtp5.safetensors`, so its two recipes (`hyperflare-gb202`, `hyperflare-gb202-disk`) set `entry` to that name.
  - Only the Qwen4 `gb202` and DeepSeek `gb300` repos hold a `publisher.json`. The other three checkpoints (both Flash-Next, Qwen4 `gb10`) list the Qwen4 `gb202` repo's `publisher.json` under `extra`, with its own `repo` and `revision` (`ca74a193...`), so the agent adds it to the folder after the repo download. It is the `local-inference-lab` profile that every recipe's approve flags already name (key `937c0143...a8c1`).
  - The catalog test checks that each recipe's entry and `publisher.json` are in `required` or `extra`, with a pinned revision and sha256, and that the catalog file stays small (it was 183 KB with every file listed, it is 14 KB now).
- **Verified by a real run: only Qwen4 `hyperflare-gb202-tp1`** (RTX 5090). The other five recipes have the right inputs by the catalog check, but were not run (they need 90 GB or more of GPU memory, or Spark or Station hardware), so the single-core Flash-Next run and the `publisher.json` borrowed from the Qwen4 repo are untested.

### Matrix of models by hardware
Generated from the recipes' `requires`: OS, architecture, GPU platform, name, `integrated`, `vram_mb_min` against `usable_mb`, `ram_mb_min` against host RAM. F = a HyperFlare recipe is offered, `none` = no recipe is offered. This is what the catalog offers, not what is verified (see the note above).

| Model | RTX PRO 6000 Win x64 | RTX PRO 6000 Linux x64 | GeForce RTX 5090 Win x64 | GeForce RTX 5090 Linux x64 | GB10 32 GB Win | GB10 64 GB Win | GB10 128 GB Win | DGX Spark 64 GB Linux | DGX Spark 128 GB Linux |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-flash-next | F | F | none | none | none | none | F | none | F |
| qwen4-35b-a3b | F | F | F | F | none | F | F | F | F |
| deepseek-v4.1-flash | none | none | none | none | none | none | none | none | none |

`usable_mb` used for the columns: RTX PRO 6000 97,886 MB; RTX 5090 about 32,000 MB; GB10 system 64 GB (Windows) 46,398 MB, measured by Joel Fernandes on driver 621.47 (a different 64 GB Spark gave 52,374 MB earlier, so the figure varies by machine); GB10 system 128 GB (Windows) 112,301 MB, measured; DGX Spark 128 GB (Linux) 124,607 MB, measured; GB10 system 32 GB about 27,100 MB (estimated); DGX Spark 64 GB about 61,000 MB (estimated).

**Qwen4 `hyperflare-gb10` floor: 44,000 MB.** It was 50,000, which rejected a 64 GB GB10 system with 46,398 MB usable although the model runs there. Joel Fernandes measured on that machine (Windows ARM64, driver 621.47, Flare 0.7.5): about 41.5 GiB (42,496 MiB) in use after a short chat, ready in 63 s, first answer in 1.0 s, 28 to 44 tok/s. The floor sits about 1.5 GB above that footprint and below the machine's usable memory. It is a judgement from one machine: the true minimum was not measured, Flare takes the memory it is given (no recipe sets a memory limit), that run used Flare 0.7.5 (the catalog pins 0.7.4) and the earlier download flow, and the offline flow with the borrowed `publisher.json` has not been run on a Spark. His branch lowered it to 30,000, which would offer the recipe on machines that cannot hold the model. The `gb300` recipe needs a DGX Station on Linux, so it matches none of these hosts.

### Command the router runs for Flare
The engine's `cmd` from the catalog, then the recipe's `args`:
```
{exe} run {model_path}/{entry} --offline
      --publisher-keys {model_path}/publisher.json
      --gpus {gpus} --trust-store {state_dir}/trust.toml
      --host 127.0.0.1 --port {port}  <recipe args>  [--max-concurrency N]
```
- `{entry}` is the recipe's `entry` (default `model.safetensors`).
- `--offline` makes Flare use only what is in `model_path`; it never fetches. It needs a publisher profile, which is the repo's own `publisher.json` (one of the checkpoint files). There is no `flare download`, `--cache-dir` or `--core-cache` any more.
- `{gpus}` is the GPU index the hardware probe picked for the recipe (`0` on one GPU). `{state_dir}` is a folder under the router's state directory for the engine's trust store.
- A load with `max_concurrency` appends `--max-concurrency N` and drops the recipe's own copy. Flare has no context-length flag.
- Verified by hand (Flare 0.7.4, RTX 5090, Qwen4 `gb202`, commit `ca74a193`): the full repo (50 files, 33.0 GiB) downloaded over plain HTTP with every file hash-checked; `flare run <folder>/model.safetensors --offline --publisher-keys <folder>/publisher.json ...` then answered chat from that folder with no other cache. A killed `flare download` also resumes, and a renamed cache still runs.

## 5. Typical flows

**First run of a model (the agent transfers, the server matches and runs):**
1. `GET /models/catalog` returns the models that fit this host and their recipes; `assets` totals give the size to show the user.
2. `GET /models/catalog?model=qwen4-35b-a3b&assets=1` returns the engine archive and checkpoint files to fetch.
3. The agent downloads into its own cache with its own progress, pause and resume: the engine zip (sha256 from the catalog) and the whole checkpoint repo at the pinned commit (count, bytes and manifest hash from the catalog, per-file sha256 from the repo's listing), plus any `extra` files. It unpacks the engine zip into `engine_dir` and keeps the repo files in `model_path`.
4. `POST /models/load?wait=1` with `model`, `engine_dir`, `model_path` (and optional limits). With `wait=1` the call answers when the engine is ready.
5. `POST /v1/chat/completions` with `"model":"qwen4-35b-a3b"`.
6. `POST /models/unload?wait=1` when done.

**Later runs.** The agent already has the folders (same `engine.id` and `checkpoint.id` as the catalog says), so it goes straight to step 4. The server stats the required files itself and answers 409 `assets_incomplete` if something vanished.

**Server restart.** The server keeps no folders across restarts, so the agent sends them with the first load. While the server stays up, `{"model":"X"}` alone reloads with the last folders and limits.

**Cache management** (delete an old engine or checkpoint, show disk use) is entirely the agent's. The server holds no registry and has nothing to forget. Unload the model first, because a running engine holds its files open.

**Optional:** `GET /hardware` for an agent that wants to show GPU and memory. The normal flow does not call it, because `GET /models/catalog` already filters by the host.

## 6. Endpoints on the engine itself (not the router)
The router talks to an external engine only through these, on `127.0.0.1:<port>` that it chose:

| Endpoint | Use |
|---|---|
| `GET <ready path>` (default `/health`) | Polled every 250 ms until it returns 200. HyperFlare returns 200 `{"status":"ok"}` when ready and 503 once it is stopping or has failed. |
| `GET /v1/models` | Read once when the engine is ready, and shown in `GET /models`. |
| `POST /v1/chat/completions` and other OpenAI routes | Receive the proxied requests. |

## 7. Test results
Real Flare through the router: `EXTERNAL/tests/flare_e2e_test.py` (Windows x64 CPU router build, Flare 0.7.4, RTX 5090, Qwen4 `gb202` checkpoint at `ca74a193`, folders prepared by the caller, no network): catalog and folder checks, three load errors, load, `loaded` status, chat ("Four"), refusal of a second load, unload, reload from the remembered folders, unload; the checkpoint folder is untouched. **15 of 15 pass** (2026-12-18); the load with `?wait=1` took 14 s. Without `?wait=1` the first run of this test showed the call returning at once with status `loading`, which is how the waiting note above came to be written.

Windows x64 CPU build (commit `f5a9d8f1d`). These ran before the rebase onto `faf42601d` and were not repeated after it (upstream changed only llama.cpp catalog files and 2 lines of this file).

| Suite | Result | Network |
|---|---|---|
| `EXTERNAL/tests/catalog_api_test.py BINARY` | 159 of 159 | none |
| `EXTERNAL/tests/edge_api_test.py BINARY` | 45 of 45 | none |
| pytest `unit/test_engine.py` and `unit/test_router.py` | 38 passed, 1 skipped | none |
| real `catalog.flare.json` on the RTX 5090 host | `hyperflare-gb202-tp1` compatible, assets 50 files; removed endpoints answer 404 or 409 | none |

`catalog_api_test.py` builds a fake engine script in a temp `engine_dir`, a fake checkpoint folder with files of the catalog's sizes, and a catalog that points at them. It covers the catalog list and `assets=1`; the removed endpoints; every load error (relative path, `..`, missing folder, missing exe, missing or short file, incompatible recipe, bad limits); limits, timeouts and reload; `--allowed-root` including a link that escapes; 17 invalid catalogs refused at start-up; layered catalogs and the API key; no-catalog behaviour; the real Flare catalog's shape and the Spark memory gates.

Earlier baselines on this branch (before the redesign): `api_test.py` (stock router, real GGUF download, load, chat, delete) 38 of 38; wider server pytest suite 643 passed, 26 skipped, 1 failed (`test_completion_stream_with_openai_library_stops`, which fails on stock master too).

**Not run on the redesigned code:** `api_test.py`, the wider pytest suite and `ctest`. The other five Flare recipes were not run (see section 4). Linux, concurrent clients and the Spark and DGX Station hosts were tested only with the earlier download-based flow.

### Hardware measurements that still hold
- **Linux DGX Spark 128 GB (2026-12-16):** one GPU `NVIDIA GB10`, `pci_device_id` `0x2e12`, `integrated` true, `vram_mb` 124,607 (all host RAM), found through sysfs; the three `gb10` recipes resolve compatible.
- **Windows ARM64 GB10 system 128 GB:** `usable_mb` 112,301 (see the table under `GET /hardware`).
- **DGX Station (Windows ARM64, RTX PRO 6000 and GB300):** DXGI lists only the PRO 6000, so the GB300 (`0x31c2`) is read from the PnP device list. GPUs are ordered as CUDA orders them (GB300 first), the number Flare takes in `--gpus`. Under Windows, Flare on the GB300 fails to allocate model memory (`cuMemCreate(host)`), so the `gb300` recipe is Linux only; Flash-Next with embedding tables in RAM fails on the PRO 6000 there, so the aarch64 recipe uses `disk`.

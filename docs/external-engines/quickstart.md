# Quick start: external engines in llama-server

This guide starts `llama-server` as a router with the HyperFlare catalog, downloads one model, runs a chat and stops it. For every endpoint and error, see [api.md](api.md). For the design, see [design.md](design.md).

The server never downloads anything. Your app (the agent) asks the server what a model needs, downloads and unpacks the files, and gives the server the two folders. The server checks them, starts the engine and proxies the OpenAI-compatible API.

## 1. Build

```sh
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -t llama-server
```

Prebuilt packages hold `llama-server` and its runtime libraries. They need only the NVIDIA driver.

## 2. Start the router with the catalog

```sh
llama-server --models-catalog tools/shim/catalogs/catalog.flare.json --host 127.0.0.1 --port 8080
```

| Option | Use |
|---|---|
| `--models-catalog PATH` | catalog file; repeat to layer several (later files win) |
| `--allowed-root PATH` | optional; `engine_dir` and `model_path` must be inside one of these folders |
| `--api-key KEY` | optional; clients then send `Authorization: Bearer KEY` |

Check it is up:

```sh
curl http://127.0.0.1:8080/health
```

## 3. See what this host can run

```sh
curl http://127.0.0.1:8080/models/catalog
```

The answer lists the models whose recipes match this host's OS, CPU architecture, GPU and memory, best recipe first. Add `?all=1` to also see the recipes that do not match, with the reason.

## 4. Get the file list for one model

```sh
curl "http://127.0.0.1:8080/models/catalog?model=qwen4-35b-a3b&assets=1"
```

The recipe's `assets` tell you what to download:

- `engine.files[]`: the engine archive (`url`, `sha256`, `size`), and `engine.expand`: how to unpack it (`archive`, `exe`, `exe_sha256`).
- `checkpoint`: the Hugging Face `repo` and its `revision` (a 40-character commit). Download the whole repository at that commit. `required[]` and `extra[]` list the files the server checks, with size and sha256. An `extra` file can come from another repository; its `url` says which.

## 5. Download and unpack (the agent's job)

The example below uses Linux x86_64 and Hugging Face's `hf` command. Take the URLs and hashes from your own `assets` answer, not from this page.

```sh
CACHE=/data/agent-cache

# engine: download, check the sha256, unpack into engine_dir
curl -L -o flare.tgz "<engine.files[0].url>"
echo "<engine.files[0].sha256>  flare.tgz" | sha256sum -c -
mkdir -p $CACHE/engine/hyperflare-0.7.11 && tar -xzf flare.tgz -C $CACHE/engine/hyperflare-0.7.11

# checkpoint: the whole repo at the pinned commit, as plain files
hf download <checkpoint.repo> --revision <checkpoint.revision> --local-dir $CACHE/checkpoints/qwen4-gb202

# extra files go into the same folder, only when the catalog's checkpoint.extra is not empty: the Qwen4 gb202, DeepSeek
# and Ergo checkpoints have none (their publisher.json is in the repo), the Qwen4 gb10 checkpoint lists its publisher.json
curl -L -o $CACHE/checkpoints/<your folder>/publisher.json "<checkpoint.extra[0].url>"
```

- Use `--local-dir`. The Hugging Face cache folder (`snapshots/...`) holds links, which HyperFlare does not accept.
- A private or gated repository needs a token (`HF_TOKEN`). The server never sees it.
- After unpacking, `engine_dir` must hold the program at the catalog's `exe` path (for HyperFlare `flare/flare`, or `flare/flare.exe` on Windows).

## 6. Load the model

```sh
curl -X POST "http://127.0.0.1:8080/models/load?wait=1" -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b",
  "recipe": "hyperflare-gb202-tp1",
  "engine_dir": "/data/agent-cache/engine/hyperflare-0.7.11",
  "model_path": "/data/agent-cache/checkpoints/qwen4-gb202"
}'
```

Paths must be absolute. On Windows, write backslashes as `\\` in JSON. `recipe` is optional; without it the server picks the best recipe for this host. With `?wait=1` the call returns when the engine is ready:

```json
{"success":true,"model":"qwen4-35b-a3b","recipe":"hyperflare-gb202-tp1","engine":"hyperflare","ready_timeout_s":120}
```

Before it starts the engine, the server checks that the engine program matches the catalog's `exe_sha256` and that every `required` and `extra` file is in `model_path` with the right size.

## 7. Chat

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "max_tokens": 512
}'
```

Any OpenAI client works with base URL `http://127.0.0.1:8080/v1`. Reasoning models return their reasoning in `reasoning_content`; give them enough `max_tokens` to reach the answer.

## 8. Status and unload

```sh
curl http://127.0.0.1:8080/models            # status of every model: loading, loaded, unloaded, failed
curl -N http://127.0.0.1:8080/models/sse     # live status events
curl -X POST "http://127.0.0.1:8080/models/unload?wait=1" -H "Content-Type: application/json" -d '{"model":"qwen4-35b-a3b"}'
```

While the server runs, `{"model":"qwen4-35b-a3b"}` alone reloads the model with the folders of its last load. After a server restart, send the folders again.

## 9. Common errors

| Answer | Meaning | Fix |
|---|---|---|
| 400 `path_not_found` / `path_not_allowed` | a folder does not exist, is not absolute, or is outside `--allowed-root` | check the paths |
| 400 `exe_not_found` | no engine program at the catalog's `exe` path in `engine_dir` | unpack the archive into `engine_dir` |
| 409 `engine_hash_mismatch` | the engine program is not the version the catalog pins | unpack the catalog's archive again |
| 409 `assets_incomplete` | checkpoint files are missing or have the wrong size (`missing` lists them) | download the checkpoint again |
| 400 `recipe_not_compatible` | the recipe does not fit this host | use `GET /models/catalog` to pick another |
| 500 `model_load_failed` | the engine exited; `error.log_tail` has its last output | read the log tail (for example an out-of-memory error) |
| 504 `model_load_timeout` | the engine was not ready in time | raise `ready_timeout_s` in the load request |

# External-engine router: high-level design

## What this adds

`llama-server` in router mode is the single front door for an agent (Hermes). The agent asks what the host can run
and which files that needs, downloads and unpacks them itself, then tells the router where they are. The router
checks the folders, starts the inference engine and proxies the OpenAI-compatible API. HyperFlare is the engine in
the shipped catalog. Everything specific to an engine or a vendor is **data** (a catalog JSON file), not code.

**The server never downloads.** The agent owns the transfer: progress, pause and resume, sha256 checks, unpacking
and the cache. The server owns the catalog, the hardware match and the process. There is no register step, no
package store and no engine installer in the server.

The new code lives in `tools/shim/` (catalog, hardware probe, engine adapter) and is compiled into the existing
`llama-server`. There is no new binary. The upstream files only carry small hooks.

## 1. Components: existing and new

```mermaid
flowchart LR
  app["Agent / app<br/>(Hermes, Web UI)<br/>downloads, verifies, unpacks"]

  subgraph LS["llama-server (router mode), existing"]
    direction TB
    http["HTTP + SSE<br/>/v1/*, /models, /props"]
    reg["Model registry<br/>+ LRU scheduler"]
    mon["Process monitor<br/>spawn / stop / state"]
    http --> reg --> mon
  end

  subgraph SH["tools/shim, new (same binary)"]
    direction TB
    routes["Routes<br/>/models/catalog, /hardware,<br/>/models/load (recipe form)"]
    cat["Catalog<br/>recipes, engines, checkpoints"]
    hw["Hardware probe<br/>PCI ids, memory, OS"]
    chk["Folder check<br/>paths, exe, file sizes"]
    eng["Engine adapter<br/>cmd template, ready probe"]
    routes --> cat
    cat --> hw
    routes --> chk
    eng
  end

  catalogjson[("catalog.*.json<br/>data only")]
  disk[("Agent's cache<br/>engine folder + checkpoint folder")]
  child["llama-server child<br/>(stock models)"]
  ext["External engine<br/>(HyperFlare, any<br/>OpenAI-compatible server)"]

  app --> http
  app -- "download, sha256, unpack" --> disk
  http -. "hooks" .-> routes
  reg -. "hook: engine spawn" .-> eng
  mon -. "hook: ready probe" .-> eng
  cat --- catalogjson
  chk -- "stat only" --> disk
  mon --> child
  mon --> ext
  ext -- "reads files" --> disk
  http -- "proxy /v1/*" --> child
  http -- "proxy /v1/*" --> ext
```

Solid boxes inside `llama-server` are unchanged. The dotted lines are the only places where upstream files call
into `tools/shim`. Without `--models-catalog` the shim routes do not exist and the router is stock.

## 2. Request flow for one model

```mermaid
sequenceDiagram
  participant A as Agent
  participant R as Router (llama-server)
  participant E as Engine
  A->>R: GET /models/catalog?model=X&assets=1
  R-->>A: best recipe for this host, engine files, and the checkpoint repo at a pinned commit (totals, manifest hash)
  Note over A: download with progress, pause, resume<br/>verify sha256, unpack the engine zip
  A->>R: POST /models/load?wait=1 {model, engine_dir, model_path}
  R->>R: check paths (--allowed-root), exe, file sizes
  R->>E: spawn from the catalog command template
  R->>E: poll ready path until 200
  R-->>A: 200 (model, recipe, engine)
  A->>R: POST /v1/chat/completions
  R->>E: proxy unchanged
  E-->>A: response
  A->>R: POST /models/unload
```

`GET /hardware` is not in the flow. It stays as an optional call for an agent that wants to show the GPU and memory.

## 3. Why the agent downloads

- **One owner of the cache.** The agent decides where files go, when to delete them and how to show disk use. The
  server holds no registry, so there is nothing to forget or to get out of step with the disk.
- **Real progress and control.** Pause, resume and retry are the agent's UI. The server only has to answer
  `loading` and `loaded`.
- **Smaller trusted surface in the server.** No TLS client, no archive extraction, no hashing and no write access
  to the agent's cache. The server only reads file metadata of what it is told to run.
- **Frozen inputs.** The catalog pins each checkpoint to a 40-hex commit and states the repo's exact file count, total
  bytes and a manifest hash, so the agent can verify exactly what it fetched without the catalog listing every file. A new commit is a catalog change that the agent sees as a new `checkpoint.id`.

What the server still checks on `POST /models/load`: both folders are absolute, have no `..`, exist, and sit under
`--allowed-root` when it is set (links are resolved first); the engine exe named by the catalog is inside
`engine_dir`; the few `required` checkpoint files (the file the engine starts on, `publisher.json`) exist with the
catalog's size. A mismatch is 409 `assets_incomplete`. It does not look at the rest of the repo and does not hash, so a
missing or corrupt file elsewhere is caught by the agent's own checks, not by the server.

## 4. Why it is IHV independent

```mermaid
flowchart TB
  subgraph DATA["Data (catalog JSON): the only place a vendor appears"]
    plat["platforms<br/>id -> vendor + PCI ids"]
    eng["engines<br/>command, ready path, limit flags"]
    pk["packages<br/>url + sha256 + size per OS/arch"]
    ck["checkpoints<br/>repo, commit, files + sha256"]
    rec["recipes<br/>requires: os, arch, gpu, vram"]
  end
  subgraph CODE["Generic code (tools/shim): no vendor names"]
    probe["Probe: PCI vendor/device/subsystem<br/>from the OS (sysfs, DXGI, setupapi)"]
    mem["Memory: GPU backend if present,<br/>else OS budget (DXGI/D3DKMT)"]
    match["Matcher: requires vs host"]
    spawn["Spawn + proxy:<br/>command template + HTTP"]
  end
  opt["Optional enrichment<br/>(NVML, when the driver has it)"]
  probe --> match
  mem --> match
  opt -.-> mem
  plat --> match
  rec --> match
  eng --> spawn
  ck --> spawn
  pk --> spawn
```

- **Identity comes from the OS, not a vendor SDK.** PCI vendor, device and subsystem ids are read from sysfs (Linux)
  or DXGI and setupapi (Windows). A rule such as `gpu.vendor = 0x1002` works the same as `0x10de`.
- **Memory comes from the GPU backend when there is one, from the OS budget otherwise.** On an integrated GB10 the OS
  budget equals what CUDA reports (112,301 MB), so a CPU-only router sizes it correctly.
- **An engine is a command line and an HTTP port.** The router starts it from a template, waits for a path to answer
  200, and proxies OpenAI-compatible requests. It has no engine-specific protocol.
- **Adding a vendor, a chip or an engine is a catalog edit.** A new GPU is a `platforms` entry, a new engine is an
  `engines` entry plus a package, a new model is a recipe plus its checkpoint.
- **Limits today:** the catalog only contains NVIDIA hardware and the HyperFlare engine. NVML is NVIDIA only; it is
  optional and used only for compute-only adapters the OS does not list (the DGX Station GB300).

## 5. Trust model

The server starts a program from a folder the caller names, so the folders are a trust boundary:

- the exe's relative path, the command line and the recipe flags come from the catalog, never from the request;
- `--allowed-root` (repeatable) confines `engine_dir` and `model_path`, after links are resolved;
- the API key protects `/models/load`;
- the engine program must match the sha256 the catalog pins (`exe_sha256` per OS and architecture): the server hashes the
  file before every start and answers 409 `engine_hash_mismatch` otherwise, so a fake program in a folder a caller
  picked is not run. This covers the program file only: libraries beside it, a swap between the check and the start, and
  a tampered catalog are not covered (next steps: pin the whole engine folder, protect or sign the catalog);
- the server does not verify the checkpoint files; the agent must, before it passes a folder;
- `POST /models` is refused (409 `downloads_disabled`) while a catalog is loaded, so no download path is left.

## 6. Where the code lives (maintenance)

| Location | Role |
|---|---|
| `tools/shim/` | All new logic (catalog, routes, hardware probe, engine adapter); never conflicts with upstream |
| `tools/server/server-models.cpp` | Hooks: engine branch in spawn, monitor ready probe, status |
| `tools/server/server.cpp` | Route registration; catalog routes only with `--models-catalog` |
| `common/arg.cpp`, `arg.h`, `common.h` | Preset-only keys (`engine`, `engine-cmd`, ...); `--models-catalog`, `--allowed-root` |

Behavior without any catalog flag or external-engine preset is unchanged: the hooks are inactive. Removed from the
earlier design: server-side package install, sha256 and archive code, the engine `fetch` commands, `GET /engines`,
`/packages`, `--package-bin`, `--engines-autoinstall`, and the llama.cpp recipes.

## 7. Not covered

- Catalog entries for non-NVIDIA hardware and further engines.
- Real runs of every Flare recipe. All recipes share one command; a recipe's `entry` names its weights file and the
  checkpoint lists a `publisher.json` (borrowed from the Qwen4 `gb202` repo where its own repo has none). The catalog
  test checks the inputs, but only Qwen4 `gb202` was run offline; the others need more GPU memory or Spark and
  Station hardware.
- Publisher license acceptance shown to the user (the catalog's recipe args carry the approve flags; license text is
  still to do). Clearing Flare's licensing with legal and OSRB is separate.
- A reload after a server restart needs the folders again; the last-load memory is in process only.
- A Linux integrated GPU without a backend has no OS memory figure, so it is sized from the backend's total or host RAM.

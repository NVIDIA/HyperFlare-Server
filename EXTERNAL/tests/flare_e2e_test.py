#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Real HyperFlare through the router, from folders the caller prepared (no network).

Usage: python flare_e2e_test.py LLAMA_SERVER FLARE_BIN_DIR CHECKPOINT_DIR [PORT]

  LLAMA_SERVER    the router binary
  FLARE_BIN_DIR   a folder holding the unpacked Flare package files (flare.exe or flare); it is copied into
                  <tmp>/engine/flare so that the catalog's exe path flare/flare[.exe] exists
  CHECKPOINT_DIR  the downloaded nvidia/Qwen4-35B-A3B-FP4-Local repo, gb202-beta branch, at the catalog's commit
                  (model.safetensors, publisher.json, deployments/..., weights/...); every file is checked for the
                  catalog size, not copied

Needs a GPU the recipe accepts (an RTX 5090 or other GB202 with at least 24 GB), about 88 GB of disk for the whole
gb202-beta branch (a single-GPU run reads about 33 GB of it) and the GPU memory Flare asks for. Starts one router on 127.0.0.1 and stops only that process.
"""
import json, os, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

if len(sys.argv) < 4:
    sys.exit(__doc__)
BIN, FLARE_BIN, CKPT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 18790
WIN = os.name == "nt"
HERE = Path(__file__).resolve().parent
CATALOG = HERE.parent.parent / "tools" / "shim" / "catalogs" / "catalog.flare.json"
MODEL, RECIPE = "qwen4-35b-a3b", "hyperflare-gb202-tp1"
base = f"http://127.0.0.1:{PORT}"
passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS", name)
    else:
        failed += 1
        print("FAIL", name, detail)


def call(method, path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


tmp = Path(tempfile.mkdtemp(prefix="flare_e2e_"))
exe_name = "flare.exe" if WIN else "flare"
engine_dir = tmp / "engine"
shutil.copytree(FLARE_BIN, engine_dir / "flare")
log = open(tmp / "server.log", "wb")
cmd = [BIN, "--host", "127.0.0.1", "--port", str(PORT), "--models-catalog", str(CATALOG), "--allowed-root", str(tmp),
       "--allowed-root", str(CKPT.parent)]
env = dict(os.environ, LLAMA_CACHE=str(tmp / "cache"))
srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                       creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
try:
    for _ in range(60):
        try:
            if call("GET", "/health", timeout=2)[0] == 200:
                break
        except Exception:
            time.sleep(0.5)
    else:
        sys.exit("router did not start, see " + str(tmp / "server.log"))

    st, cat = call("GET", f"/models/catalog?model={MODEL}&recipe={RECIPE}&assets=1")
    rec = cat["data"][0]["recipes"][0] if st == 200 and cat["data"] else {}
    check("catalog offers the Qwen4 gb202 recipe on this host", rec.get("compatible") is True, (st, rec.get("reason")))
    ck = rec.get("assets", {}).get("checkpoint", {})
    req_files = ck.get("required", []) + ck.get("extra", [])
    short = [f["path"] for f in req_files if not (CKPT / f["path"]).is_file() or (CKPT / f["path"]).stat().st_size != f["size"]]
    check("the checkpoint folder holds every required file at its size", req_files and not short, short[:3])
    # what the agent checks after downloading the whole repo: the count and the bytes the catalog pins
    have = [f for f in CKPT.rglob("*") if f.is_file() and f.suffix != ".md" and f.name != ".gitattributes"]
    check("the downloaded repo matches the catalog's file count and byte total",
          len(have) == ck.get("files") and sum(f.stat().st_size for f in have) == ck.get("bytes"), (len(have), ck.get("files"), ck.get("bytes")))
    if short:
        sys.exit("checkpoint folder is not complete")

    # errors before anything starts
    st, r = call("POST", "/models/load", {"model": MODEL, "engine_dir": str(engine_dir), "model_path": str(tmp / "nope")})
    check("a missing model_path is path_not_found", st == 400 and r["error"]["type"] == "path_not_found", (st, r))
    (tmp / "empty").mkdir()
    st, r = call("POST", "/models/load", {"model": MODEL, "engine_dir": str(engine_dir), "model_path": str(tmp / "empty")})
    check("an empty model_path is assets_incomplete", st == 409 and r["error"]["type"] == "assets_incomplete", (st, r))
    st, r = call("POST", "/models/load", {"model": MODEL, "engine_dir": str(tmp / "empty"), "model_path": str(CKPT)})
    check("an engine_dir without the exe is exe_not_found", st == 400 and r["error"]["type"] == "exe_not_found", (st, r))

    # the real load
    t0 = time.time()
    st, r = call("POST", "/models/load?wait=1", {"model": MODEL, "engine_dir": str(engine_dir), "model_path": str(CKPT),
                                                "max_concurrency": 2, "ready_timeout_s": 600})
    check("load answers 200 with the recipe", st == 200 and r.get("recipe") == RECIPE and r.get("engine") == "hyperflare", (st, r))
    print(f"  load took {time.time() - t0:.0f} s")
    if st != 200:
        print(open(tmp / "server.log", errors="replace").read()[-3000:])
    else:
        st, m = call("GET", "/models")
        row = [x for x in m["data"] if x["id"] == MODEL]
        check("the model is listed as loaded", row and row[0]["status"]["value"] == "loaded", row)
        st, r = call("POST", "/v1/chat/completions", {"model": MODEL, "max_tokens": 64, "messages": [
            {"role": "user", "content": "What is 2+2? Answer with one word."}]}, timeout=300)
        msg = (r.get("choices") or [{}])[0].get("message", {})
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        check("chat through the router returns text", st == 200 and len(text) > 0, (st, r))
        print("  reply:", text.strip()[:120].replace("\n", " "))
        st, r = call("POST", "/models/load", {"model": MODEL})
        check("loading an already running model is refused", st == 400, (st, r))
        st, r = call("POST", "/models/unload?wait=1", {"model": MODEL})
        check("unload answers 200", st == 200, (st, r))
        st, m = call("GET", "/models")
        row = [x for x in m["data"] if x["id"] == MODEL]
        check("the model is unloaded afterwards", row and row[0]["status"]["value"] == "unloaded", row)
        # reload with no folders in the body reuses the last load
        st, r = call("POST", "/models/load?wait=1", {"model": MODEL})
        check("a reload with only the model name reuses the last folders and comes up", st == 200, (st, r))
        st, r = call("POST", "/models/unload?wait=1", {"model": MODEL})
        check("second unload answers 200", st == 200, (st, r))
    left = [f for f in CKPT.rglob("*") if f.is_file()]
    check("the server left the checkpoint folder alone (files still there)", len(left) >= ck.get("files", 0), len(left))
finally:
    srv.terminate()
    try:
        srv.wait(30)
    except subprocess.TimeoutExpired:
        srv.kill()
    log.close()
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{passed}/{passed + failed} passed")
sys.exit(1 if failed else 0)

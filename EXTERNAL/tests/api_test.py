#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Live test of the llama-server router management API (stdlib only), with an isolated cache.

Usage: python api_test.py PATH_TO_LLAMA_SERVER [PORT]
Needs a build with HTTPS (LLAMA_OPENSSL=ON, LLAMA_BUILD_LIBRESSL=ON or LLAMA_BUILD_BORINGSSL=ON) and
internet access: it downloads ggml-org/gemma-3-270m-GGUF:Q8_0 (about 300 MB) into a temp cache.
Also starts the fake external engine from tools/server/tests/fixtures/fake_engine.py.
"""
import json, os, signal, subprocess, sys, tempfile, threading, time, urllib.parse, urllib.request, urllib.error

BIN = sys.argv[1]
FAKE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "server", "tests", "fixtures", "fake_engine.py")
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18081
WIN = os.name == "nt"
BASE = f"http://127.0.0.1:{PORT}"
HF_MODEL = "ggml-org/gemma-3-270m-GGUF:Q8_0"
KEY = None
results, events = [], []


def req(method, path, data=None, timeout=60, key=None):
    body = json.dumps(data).encode() if data is not None else None
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    r = urllib.request.Request(BASE + path, data=body, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try: return e.code, json.loads(raw)
        except Exception: return e.code, {"raw": raw.decode(errors="replace")}


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "   " + str(detail)[:300]), flush=True)


def get_model(mid):
    for m in req("GET", "/models")[1].get("data", []):
        if m["id"] == mid: return m
    return None


def wait_status(mid, want, timeout=120):
    t0 = time.time(); last = None
    while time.time() - t0 < timeout:
        m = get_model(mid); last = m and m["status"]["value"]
        if last in want: return last
        time.sleep(0.5)
    return last


def sse_reader(key=None):
    def run():
        h = {"Authorization": "Bearer " + key} if key else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + "/models/sse", headers=h), timeout=600) as r:
                for line in r:
                    line = line.decode().strip()
                    if line.startswith("data:"):
                        try: events.append(json.loads(line[5:]))
                        except Exception: pass
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


def start(extra, env_extra):
    d = tempfile.mkdtemp()
    ini = os.path.join(d, "p.ini")
    cmd = f'"{sys.executable}" "{FAKE}" --host {{host}} --port {{port}} --artifact {{artifact}}'
    open(ini, "w").write(f"[ext-model]\nengine = fake\nengine-cmd = {cmd}\nartifact = org/fake-model\n")
    env = dict(os.environ, LLAMA_CACHE=os.path.join(d, "cache"), **env_extra)
    log = open(os.path.join(d, "router.log"), "w")
    p = subprocess.Popen([BIN, "--models-preset", ini, "--host", "127.0.0.1", "--port", str(PORT), *extra],
                         stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
    for _ in range(100):
        try:
            if req("GET", "/health", timeout=2)[0] == 200: return p, d
        except Exception: pass
        time.sleep(0.2)
    raise RuntimeError("no start: " + open(log.name).read()[-1000:])


def stop(p):
    p.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGINT)
    try: p.wait(20)
    except subprocess.TimeoutExpired: p.kill()


# ---------------- run 1: no auth ----------------
p, d = start([], {})
try:
    sse_reader()
    s, b = req("GET", "/health"); check("GET /health 200 ok", s == 200 and b.get("status") == "ok", (s, b))
    s, b = req("GET", "/props"); check("GET /props role=router", s == 200 and b.get("role") == "router", (s, b))
    s, b = req("GET", "/hardware")
    gpus = b.get("gpus", [])
    check("GET /hardware has os, arch, gpus list", s == 200 and b.get("os") in ("windows", "linux", "macos") and b.get("arch") and isinstance(gpus, list), (s, b))
    print("  host:", b.get("os"), b.get("arch"), [(g.get("name"), g.get("pci_device_id"), g.get("vram_mb")) for g in gpus])
    s, b = req("GET", "/models")
    m = get_model("ext-model")
    check("GET /models lists external model with engine/artifact", m and m.get("engine") == "fake" and m.get("artifact") == "org/fake-model" and m["status"]["value"] == "unloaded", m)
    check("GET /v1/models same list", req("GET", "/v1/models")[1].get("data") is not None)

    # error cases
    s, b = req("POST", "/models/load", {"model": "nope"}); check("load unknown -> 404 not_found_error", s == 404 and b["error"]["type"] == "not_found_error", (s, b))
    s, b = req("POST", "/models/unload", {"model": "ext-model"}); check("unload not-running -> 400", s == 400, (s, b))
    s, b = req("POST", "/models", {"model": ""}); check("POST /models empty name -> 400", s == 400, (s, b))
    s, b = req("POST", "/v1/chat/completions?autoload=false", {"model": "ext-model", "messages": [{"role": "user", "content": "hi"}]})
    check("chat with autoload=false on unloaded -> error, not loaded", s >= 400 and get_model("ext-model")["status"]["value"] == "unloaded", (s, b))

    # external engine lifecycle
    s, b = req("POST", "/models/load", {"model": "ext-model"}); check("POST /models/load accepted", s == 200 and b.get("success") is True, (s, b))
    check("external engine reaches loaded", wait_status("ext-model", {"loaded"}, 60) == "loaded")
    s, b = req("POST", "/models/load", {"model": "ext-model"}); check("load running -> 400", s == 400, (s, b))
    s, b = req("POST", "/v1/chat/completions", {"model": "ext-model", "messages": [{"role": "user", "content": "hi"}]})
    check("chat proxied to external engine", s == 200 and b.get("choices"), (s, b))
    s, b = req("DELETE", "/models?model=ext-model"); check("delete loaded/preset model refused", s >= 400, (s, b))
    s, b = req("POST", "/models/unload?wait=1", {"model": "ext-model"}); check("unload?wait=1 ok", s == 200, (s, b))
    m = get_model("ext-model"); check("after unload: unloaded, not failed", m["status"]["value"] == "unloaded" and not m["status"].get("failed"), m)
    s, b = req("POST", "/v1/chat/completions", {"model": "ext-model", "messages": [{"role": "user", "content": "hi"}]})
    check("autoload on chat for unloaded external model", s == 200, (s, b))
    req("POST", "/models/unload?wait=1", {"model": "ext-model"})

    # real GGUF download -> load -> chat -> unload -> delete
    s, b = req("POST", "/models", {"model": HF_MODEL}); check("POST /models download accepted", s == 200 and b.get("success") is True, (s, b))
    st = wait_status(HF_MODEL, {"downloaded", "unloaded"}, 300)
    check("download completes (status downloaded/unloaded)", st in ("downloaded", "unloaded"), st)
    m = get_model(HF_MODEL); check("downloaded model: source cache, can_remove", m and m.get("source") == "cache" and m.get("can_remove") is True, m)
    s, b = req("POST", "/models/load", {"model": HF_MODEL}); check("load GGUF accepted", s == 200, (s, b))
    check("GGUF reaches loaded", wait_status(HF_MODEL, {"loaded"}, 120) == "loaded")
    s, b = req("POST", "/v1/chat/completions", {"model": HF_MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    check("chat on GGUF 200", s == 200 and b.get("choices"), (s, b))
    s, b = req("GET", "/props?model=" + urllib.parse.quote(HF_MODEL, safe="")); check("GET /props?model= proxied to child", s == 200 and "default_generation_settings" in b, (s, str(b)[:200]))
    q = urllib.parse.quote(HF_MODEL, safe="")
    s, b = req("POST", "/models/unload?wait=1", {"model": HF_MODEL}); check("unload GGUF wait=1", s == 200, (s, b))
    check("GGUF unloaded after unload", get_model(HF_MODEL)["status"]["value"] in ("unloaded", "downloaded"), get_model(HF_MODEL))
    req("POST", "/models/load", {"model": HF_MODEL}); wait_status(HF_MODEL, {"loaded"}, 120)
    s, b = req("DELETE", "/models?model=" + q); check("DELETE of a LOADED cached model stops it and deletes (200)", s == 200 and b.get("success") is True, (s, b))
    s, b = req("DELETE", "/models?model=" + q); check("second DELETE of same model -> 500 not found", s == 500, (s, b))
    cache = os.path.join(d, "cache")
    left = [f for r_, _, fs in os.walk(cache) for f in fs if f.endswith(".gguf")]
    check("gguf file removed from cache dir", not left, left)
    time.sleep(1)
    check("deleted model gone from list", get_model(HF_MODEL) is None, get_model(HF_MODEL))
    s, b = req("GET", "/models?reload=1"); check("GET /models?reload=1 ok", s == 200, (s, b))
    time.sleep(1)
    kinds = sorted({(e.get("event")) for e in events})
    print("SSE events seen:", kinds, "| statuses:", sorted({e.get("data", {}).get("status") for e in events if e.get("data", {}).get("status")}))
    check("SSE delivered status_change, download_progress, download_finished, model_remove", {"status_change","download_progress","download_finished","model_remove"} <= set(kinds), kinds)
finally:
    stop(p)

# ---------------- run 2: api key ----------------
KEY = "test-key-123"
events.clear()
p, d = start(["--api-key", KEY], {})
try:
    check("/health public with api-key", req("GET", "/health")[0] == 200)
    s, b = req("GET", "/models"); check("GET /models without key -> 401", s == 401, (s, b))
    s, b = req("GET", "/models", key=KEY); check("GET /models with key -> 200", s == 200, (s, b))
    s, b = req("GET", "/hardware"); check("GET /hardware without key -> 401", s == 401, (s, b))
    s, b = req("GET", "/hardware", key=KEY); check("GET /hardware with key -> 200", s == 200, (s, b))
    s, b = req("POST", "/models/load", {"model": "ext-model"}, key="wrong"); check("wrong key rejected", s == 401, (s, b))
finally:
    stop(p)

print("\n%d/%d passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)

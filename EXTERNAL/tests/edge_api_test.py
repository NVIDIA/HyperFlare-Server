#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Edge cases of the router management API (stdlib only). No network and no model download: every model is the
fake external engine (tools/server/tests/fixtures/fake_engine.py).

Usage: python edge_api_test.py ABSOLUTE_PATH_TO_LLAMA_SERVER [PORT]

It runs against the router built into llama-server and against the shim (llama-shim), so the two can be compared.
Covers: --api-key-file and LLAMA_API_KEY with proxied requests, request validation,
two loads of the same model at once, --models-max eviction, an engine that crashes, and an invalid
engine-ready-timeout.
"""
import json, os, signal, subprocess, sys, tempfile, threading, time, urllib.request, urllib.error

BIN = sys.argv[1]
FAKE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "server", "tests", "fixtures", "fake_engine.py"))
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18120
WIN = os.name == "nt"
BASE = f"http://127.0.0.1:{PORT}"
results = []


def req(method, path, data=None, timeout=60, key=None, raw=None):
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    r = urllib.request.Request(BASE + path, data=body, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            b = resp.read()
            return resp.status, (json.loads(b) if b else {})
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return e.code, json.loads(b)
        except Exception:
            return e.code, {"raw": b.decode(errors="replace")}


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "   " + str(detail)[:300]), flush=True)


def model(mid):
    for m in req("GET", "/models")[1].get("data", []):
        if m["id"] == mid:
            return m
    return None


def status(mid):
    m = model(mid)
    return m and m["status"]["value"]


def wait_status(mid, want, timeout=40):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        last = status(mid)
        if last in want:
            return last
        time.sleep(0.3)
    return last


def fake_cmd(extra=""):
    return f'"{sys.executable}" "{FAKE}" --host {{host}} --port {{port}} --artifact {{artifact}} {extra}'


def write_ini(d, sections):
    path = os.path.join(d, "p.ini")
    with open(path, "w") as f:
        for name, (extra, more) in sections.items():
            f.write(f"[{name}]\nengine = fake\nengine-cmd = {fake_cmd(extra)}\nartifact = org/{name}\n{more}\n")
    return path


def start(sections, args, env_extra=None, port_args=None):
    d = tempfile.mkdtemp()
    ini = write_ini(d, sections)
    env = dict(os.environ, LLAMA_CACHE=os.path.join(d, "cache"), **(env_extra or {}))
    env.pop("LLAMA_API_KEY", None) if not (env_extra and "LLAMA_API_KEY" in env_extra) else None
    logp = os.path.join(d, "router.log")
    log = open(logp, "w")
    pa = port_args if port_args is not None else ["--host", "127.0.0.1", "--port", str(PORT)]
    p = subprocess.Popen([BIN, *(args(ini) if callable(args) else args), *pa], stdout=log, stderr=subprocess.STDOUT, env=env,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
    for _ in range(100):
        try:
            if req("GET", "/health", timeout=2)[0] == 200:
                return p, d, logp
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(0.2)
    tail = open(logp).read()[-800:]
    stop(p)
    raise RuntimeError("no start: " + tail)


def stop(p):
    if p.poll() is not None:
        return
    p.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGINT)
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()


SECTIONS = {"ext-a": ("", ""), "ext-b": ("--ready-delay 2", ""), "ext-crash": ("--exit-after 2", "")}

# ---------------- run 1: --opt=value forms, validation, concurrency, crash ----------------
try:
    p, d, logp = start(SECTIONS, lambda ini: ["--models-preset", ini])
except RuntimeError as e:
    check("starts with a preset", False, e)
    p = None
if p:
    try:
        check("starts with a preset", True)
        s, b = req("GET", "/health"); check("GET /health 200", s == 200, (s, b))
        check("the preset lists ext-a with its engine", (model("ext-a") or {}).get("engine") == "fake", model("ext-a"))

        # validation
        s, b = req("GET", "/no/such/route"); check("unknown GET route is 404", s == 404, (s, b))
        s, b = req("POST", "/models/load", {}); check("load with no model is a 4xx", 400 <= s < 500, (s, b))
        s, b = req("POST", "/models/load", {"model": 5}); check("load with a non-string model is a 4xx", 400 <= s < 500, (s, b))
        s, b = req("POST", "/models/load", raw=b"{not json"); check("load with a broken JSON body is 400", s == 400, (s, b))
        s, b = req("POST", "/models/load", {"model": "nope-model"}); check("load of an unknown model is a 4xx", 400 <= s < 500, (s, b))
        s, b = req("POST", "/models/unload", {"model": "nope-model"}); check("unload of an unknown model is a 4xx", 400 <= s < 500, (s, b))
        s, b = req("POST", "/models/unload", {"model": "ext-a"}); check("unload of a model that is not running is a 4xx", 400 <= s < 500, (s, b))
        s, b = req("POST", "/v1/chat/completions", {"model": "nope-model", "messages": [{"role": "user", "content": "hi"}]})
        check("chat for an unknown model is a 4xx", 400 <= s < 500, (s, b))
        s, b = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        check("chat with no model is a 4xx, not a hang or a 5xx", 400 <= s < 500, (s, b))

        # two loads of the same model at the same moment: one engine process, one loaded model
        out = []
        ts = [threading.Thread(target=lambda: out.append(req("POST", "/models/load", {"model": "ext-b"}))) for _ in range(2)]
        [t.start() for t in ts]; [t.join() for t in ts]
        check("two simultaneous loads of ext-b: neither is a 5xx", all(s < 500 for s, _ in out), out)
        check("two simultaneous loads of ext-b: it reaches loaded", wait_status("ext-b", {"loaded"}) == "loaded", status("ext-b"))
        time.sleep(1)
        started = open(logp, errors="replace").read().count("fake engine stdout line")
        check("two simultaneous loads of ext-b start exactly one engine process", started == 1, started)
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-b", "messages": [{"role": "user", "content": "hi"}]})
        check("chat reaches ext-b after the double load", s == 200 and "fake:org/ext-b" in json.dumps(b), (s, b))
        s, b = req("POST", "/models/load", {"model": "ext-b"}); check("loading a running model is a 4xx or a no-op, not a 5xx", s < 500, (s, b))
        s, b = req("POST", "/models/unload", {"model": "ext-b"}); check("unload ext-b is 200", s == 200, (s, b))
        check("ext-b reaches unloaded", wait_status("ext-b", {"unloaded"}) == "unloaded", status("ext-b"))

        # props proxied by ?model=
        req("POST", "/models/load?wait=1", {"model": "ext-a"})
        s, b = req("GET", "/props?model=ext-a"); check("GET /props?model=ext-a is answered (200 or the engine's own 404)", s in (200, 404), (s, b))
        s, b = req("GET", "/props"); check("GET /props with no model is the router's own (role router)", s == 200 and b.get("role") == "router", (s, b))

        # engine that exits by itself
        s, b = req("POST", "/models/load?wait=1", {"model": "ext-crash"})
        check("ext-crash loads", s == 200, (s, b))
        t0 = time.time()
        check("ext-crash goes unloaded after the engine exits by itself", wait_status("ext-crash", {"unloaded"}, 20) == "unloaded", status("ext-crash"))
        m = model("ext-crash")
        check("the crashed model records the engine's exit code 3", (m or {}).get("status", {}).get("exit_code") == 3, m)
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-crash", "messages": [{"role": "user", "content": "hi"}]})
        check("chat on a crashed model autoloads it again", s == 200, (s, b))
    finally:
        stop(p)

# ---------------- run 2: --api-key-file and proxied requests ----------------
d0 = tempfile.mkdtemp()
kf = os.path.join(d0, "keys.txt")
open(kf, "w").write("file-key-1\n")
try:
    p, d, logp = start({"ext-a": ("", "")}, lambda ini: ["--models-preset", ini, "--api-key-file", kf])
except RuntimeError as e:
    check("starts with --api-key-file", False, e)
    p = None
if p:
    try:
        check("starts with --api-key-file", True)
        check("/health is public with an api key file", req("GET", "/health")[0] == 200)
        s, b = req("GET", "/models"); check("GET /models without the key is 401 (key from --api-key-file)", s == 401, (s, b))
        s, b = req("GET", "/models", key="file-key-1"); check("GET /models with the file's key is 200", s == 200, (s, b))
        s, b = req("POST", "/models/load", {"model": "ext-a"}); check("load without the key is 401", s == 401, (s, b))
        s, b = req("POST", "/models/load?wait=1", {"model": "ext-a"}, key="file-key-1"); check("load with the key is 200", s == 200, (s, b))
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-a", "messages": [{"role": "user", "content": "hi"}]}, key="file-key-1")
        check("chat through the router with the key reaches the engine (200)", s == 200, (s, b))
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-a", "messages": [{"role": "user", "content": "hi"}]})
        check("chat without the key is 401", s == 401, (s, b))
    finally:
        stop(p)

# ---------------- run 3: LLAMA_API_KEY from the environment ----------------
try:
    p, d, logp = start({"ext-a": ("", "")}, lambda ini: ["--models-preset", ini], env_extra={"LLAMA_API_KEY": "env-key-2"})
except RuntimeError as e:
    check("starts with LLAMA_API_KEY", False, e)
    p = None
if p:
    try:
        check("starts with LLAMA_API_KEY", True)
        s, b = req("GET", "/models"); check("GET /models without the key is 401 (key from LLAMA_API_KEY)", s == 401, (s, b))
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-a", "messages": [{"role": "user", "content": "hi"}]}, key="env-key-2")
        check("chat with the env key autoloads and reaches the engine (200)", s == 200, (s, b))
    finally:
        stop(p)

# ---------------- run 4: --models-max 1 eviction, invalid engine-ready-timeout ----------------
try:
    p, d, logp = start({"ext-a": ("", "engine-ready-timeout = abc"), "ext-c": ("", "")}, lambda ini: ["--models-preset", ini, "--models-max", "1"])
except RuntimeError as e:
    check("starts with an invalid engine-ready-timeout", False, e)
    p = None
if p:
    try:
        check("starts with an invalid engine-ready-timeout in the preset", True)
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-a", "messages": [{"role": "user", "content": "hi"}]})
        check("chat autoloads ext-a (the invalid timeout falls back to the default)", s == 200, (s, b))
        s, b = req("POST", "/v1/chat/completions", {"model": "ext-c", "messages": [{"role": "user", "content": "hi"}]})
        check("with --models-max 1 chat for ext-c autoloads it", s == 200, (s, b))
        check("ext-a was evicted to make room (unloaded)", wait_status("ext-a", {"unloaded"}, 20) == "unloaded", status("ext-a"))
        check("ext-c is loaded", status("ext-c") == "loaded", status("ext-c"))
        loaded = [m["id"] for m in req("GET", "/models")[1].get("data", []) if m["status"]["value"] == "loaded"]
        check("only one model is loaded at a time", loaded == ["ext-c"], loaded)
    finally:
        stop(p)

# ---------------- run 5: a ready timeout, then a retry that loads and later crashes ----------------
# flip.py hangs on its first start (no /health), and on the next start runs the fake engine with --exit-after 3
flip_dir = tempfile.mkdtemp()
flip = os.path.join(flip_dir, "flip.py")
with open(flip, "w") as f:
    f.write("import os, subprocess, sys, time\n"
            f"mark = os.path.join({flip_dir!r}, 'flip.mark')\n"
            "if not os.path.exists(mark):\n"
            "    open(mark, 'w').close(); time.sleep(120); sys.exit(0)\n"
            f"sys.exit(subprocess.call([sys.executable, {FAKE!r}, *sys.argv[1:], '--exit-after', '3']))\n")
REAL_FAKE, FAKE = FAKE, flip
try:
    p, d, logp = start({"ext-flip": ("", "engine-ready-timeout = 2")}, lambda ini: ["--models-preset", ini])
except RuntimeError as e:
    check("starts with the flip engine", False, e)
    p = None
FAKE = REAL_FAKE
if p:
    try:
        req("POST", "/models/load", {"model": "ext-flip"})
        time.sleep(1)
        wait_status("ext-flip", {"unloaded"}, 20)
        st = (model("ext-flip") or {}).get("status", {})
        check("first load misses the 2 s ready timeout -> failure model_load_timeout", st.get("failure") == "model_load_timeout", st)
        s, b = req("POST", "/models/load", {"model": "ext-flip"})
        check("the retry loads", s == 200 and wait_status("ext-flip", {"loaded"}, 20) == "loaded", (s, b, status("ext-flip")))
        wait_status("ext-flip", {"unloaded"}, 20)
        st = (model("ext-flip") or {}).get("status", {})
        check("a crash after a successful retry is not reported as the old load timeout", st.get("failed") is True and st.get("exit_code") == 3 and "failure" not in st, st)
    finally:
        stop(p)

print("\n%d/%d passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)

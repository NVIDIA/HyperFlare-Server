#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Live test of the catalog and load endpoints of llama-server (stdlib only).

Usage: python catalog_api_test.py PATH_TO_LLAMA_SERVER [PORT]

The server never downloads. The caller fetches what GET /models/catalog?assets=1 lists and gives the folders to
POST /models/load (engine_dir, model_path). The test builds a throw-away catalog with a fake engine (a Python
script) and a fake checkpoint (small files with the sizes the catalog names), starts the router several times
with an isolated cache and checks:
  GET /models/catalog (summary, ?model=&recipe=&assets=1), the removed endpoints (POST /models, /packages, /engines),
  POST /models/load with engine_dir and model_path: path checks, incomplete assets, limits, timeouts, reload,
  --allowed-root, the API key, catalog validation (commit ids, hashes), layered catalogs.
No network is needed. The real Flare catalog is checked at the end for shape only.
"""
import hashlib, json, os, pathlib, platform, re, shutil, signal, subprocess, sys, tempfile, time
import urllib.error, urllib.parse, urllib.request

BIN = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18090
BASE = f"http://127.0.0.1:{PORT}"
WIN = os.name == "nt"
PY = sys.executable
HOST_OS = "windows" if WIN else "linux"
HOST_ARCH = "aarch64" if platform.machine().lower() in ("aarch64", "arm64") else "x86_64"
HERE = pathlib.Path(__file__).resolve().parent
results = []

ENGINE_PY = r'''
import argparse, json, sys, http.server
ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, required=True)
ap.add_argument("--artifact", default="")
ap.add_argument("--die-code", type=int, default=0); ap.add_argument("--delay", type=float, default=0)
args, rest = ap.parse_known_args()
if args.die_code:
    print("engine: cannot start, boom", flush=True); sys.exit(args.die_code)
if args.delay:
    import time; time.sleep(args.delay)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": self._send({"status": "ok"})
        elif self.path == "/v1/models": self._send({"object": "list", "data": [{"id": "fake", "argv": sys.argv[1:]}]})
        else: self._send({"error": "nf"}, 404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); self.rfile.read(n)
        self._send({"choices": [{"message": {"role": "assistant", "content": "hello from " + args.artifact}}]})
http.server.ThreadingHTTPServer((args.host, args.port), H).serve_forever()
'''

REV1, REV2 = "1" * 40, "2" * 40
CK_FILES = [("weights/w.bin", b"wwww"), ("model.cfg", b"cc"), ("empty.lock", b"")]


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "   " + str(detail)[:400]), flush=True)


def req(method, path, data=None, key=None, timeout=60):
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


def etype(b):
    return (b.get("error") or {}).get("type")


# ---------------- fixtures ----------------
work = pathlib.Path(tempfile.mkdtemp())
EXE_REL = "fakepkg/engine.py"


def make_engine_dir(name):
    d = work / name
    (d / "fakepkg").mkdir(parents=True)
    (d / EXE_REL).write_bytes(ENGINE_PY.encode())  # bytes, so the sha256 in the catalog is the same on every OS
    return d


def make_model_dir(name, skip=(), wrong_size=()):
    d = work / name
    for rel, data in CK_FILES:
        if rel in skip: continue
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data + b"x" if rel in wrong_size else data)
    d.mkdir(exist_ok=True)
    return d


def sha(c):
    return c * 64


def checkpoint(rev=REV1, files=None):
    # a checkpoint is the whole repo at a commit: totals and a manifest hash, and the files the server checks
    req_files = files or [{"path": rel, "size": len(data), "sha256": sha("a")} for rel, data in CK_FILES]
    return {"repo": "org/ck", "revision": rev, "files": len(req_files), "bytes": sum(int(f["size"]) for f in req_files),
            "manifest_sha256": sha("d"), "required": req_files}


def catalog():
    eng_cmd = [PY, "{exe}", "--host", "{host}", "--port", "{port}", "--artifact", "{artifact}", "--gpus", "{gpus}",
               "--model-path", "{model_path}", "--engine-dir", "{engine_dir}"]
    fake = {
        "package": "fakepkg", "cmd": eng_cmd,
        "ready": {"type": "http", "path": "/health", "timeout_s": 30}, "api": "openai",
        "ctx_args": ["--ctx-size", "{value}"], "concurrency_args": ["--max-concurrency", "{value}"],
    }
    art = {"os": HOST_OS, "arch": HOST_ARCH, "url": "https://example.com/fakepkg.tgz", "sha256": sha("b"), "archive": "tar.gz",
           "exe": EXE_REL, "size": 123, "exe_sha256": hashlib.sha256(ENGINE_PY.encode()).hexdigest()}
    req_os = {"os": [HOST_OS]}
    return {
        "schema": 1,
        "platforms": {"ga100": {"vendor": "0x10de", "pci_ids": ["0x20b0"], "sm": [80]}},
        "packages": {"fakepkg": {"version": "1.0", "artifacts": [art]}},
        "engines": {
            "fake": fake,
            "hang": dict(fake, ready={"type": "http", "path": "/health", "timeout_s": 2}),
            "plain": {k: v for k, v in fake.items() if k not in ("ctx_args", "concurrency_args")},
            "llama": {"builtin": True},
        },
        "checkpoints": {"ck": checkpoint(), "ck-other": checkpoint(REV2, [{"path": "other.bin", "size": 3, "sha256": sha("c")}])},
        "models": [
            {"name": "m-ok", "modalities": ["text"], "recipes": [
                {"id": "fake-gpu", "engine": "fake", "artifact": "org/gpu", "checkpoint": "ck", "requires": {"gpu": {"platform": ["ga100"]}}},
                {"id": "fake-ok", "engine": "fake", "artifact": "org/m-ok", "checkpoint": "ck", "args": ["--extra", "1", "--max-concurrency", "4"],
                 "limits": {"n_ctx": {"max": 65536}, "max_concurrency": {"max": 8}}, "requires": req_os},
                {"id": "fake-vram", "engine": "fake", "artifact": "org/vram", "checkpoint": "ck", "requires": dict(req_os, vram_mb_min=50000)},
            ]},
            {"name": "m-ram", "recipes": [
                {"id": "ram-huge", "engine": "fake", "artifact": "org/ram", "checkpoint": "ck", "requires": dict(req_os, ram_mb_min=1 << 40)},
                {"id": "ram-small", "engine": "fake", "artifact": "org/ram", "checkpoint": "ck", "requires": dict(req_os, ram_mb_min=1)},
            ]},
            {"name": "m-die", "recipes": [{"id": "die-1", "engine": "fake", "artifact": "org/die", "checkpoint": "ck", "args": ["--die-code", "7"], "requires": req_os}]},
            {"name": "m-hang", "recipes": [{"id": "hang-1", "engine": "hang", "artifact": "org/hang", "checkpoint": "ck", "args": ["--delay", "60"], "requires": req_os}]},
            {"name": "m-slow", "recipes": [{"id": "slow-1", "engine": "fake", "artifact": "org/slow", "checkpoint": "ck", "args": ["--delay", "1.5"], "requires": req_os}]},
            {"name": "m-plain", "recipes": [{"id": "plain-1", "engine": "plain", "artifact": "org/plain", "checkpoint": "ck", "requires": req_os}]},
            {"name": "m-pub", "recipes": [{"id": "pub-ok", "engine": "fake", "artifact": "org/pub", "checkpoint": "ck",
                                          "args": ["--approve-key", "fp-123", "--accept-publisher", "acme"], "requires": req_os}]},
            {"name": "m-two", "recipes": [{"id": "two-1", "engine": "fake", "artifact": "org/two", "checkpoint": "ck-other", "requires": req_os}]},
            {"name": "m-llama", "recipes": [
                {"id": "llama-new", "engine": "llama", "artifact": "org/y", "checkpoint": "ck", "package_min_version": "b99999999"},
                {"id": "llama-ok", "engine": "llama", "artifact": "org/y", "checkpoint": "ck"},
            ]},
        ],
    }


def write_catalog(name, obj):
    p = work / name
    p.write_text(json.dumps(obj))
    return str(p)


# ---------------- server control ----------------
def _build_number():
    r = subprocess.run([BIN, "--version"], capture_output=True, text=True)
    m = re.search(r"build (\d+)", r.stdout + r.stderr)
    return int(m.group(1)) if m else None
BUILD0 = _build_number() == 0  # built from a tree without git history: the age is unknown


class _Server(subprocess.Popen):
    logfile = ""  # where start() sends the server's output


def start(catalogs, extra=(), expect_start=True):
    d = pathlib.Path(tempfile.mkdtemp(dir=work))
    (d / "models").mkdir()
    env = dict(os.environ, LLAMA_ENGINES_DIR=str(d / "engines"), LLAMA_CACHE=str(d / "cache"))
    cmd = [BIN, "--host", "127.0.0.1", "--port", str(PORT), "--models-dir", str(d / "models")]
    for c in catalogs: cmd += ["--models-catalog", c]
    cmd += list(extra)
    log = open(d / "log.txt", "w")
    p = _Server(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0)
    p.logfile = str(d / "log.txt")
    if not expect_start:
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill()
        return p
    for _ in range(150):
        if p.poll() is not None: raise RuntimeError("server exited: " + open(p.logfile).read()[-1500:])
        try:
            if req("GET", "/health", timeout=2)[0] == 200: return p
        except Exception: pass
        time.sleep(0.2)
    raise RuntimeError("no start")


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGINT)
        try: p.wait(20)
        except subprocess.TimeoutExpired: p.kill()


def model(mid):
    for m in req("GET", "/models")[1].get("data", []):
        if m["id"] == mid: return m


def wait_loaded(mid, want="loaded", t=60):
    end = time.time() + t
    while time.time() < end:
        m = model(mid)
        if m and m["status"]["value"] == want: return True
        time.sleep(0.3)
    return False


def cat_model(view, name):
    return next((m for m in view["data"] if m["name"] == name), None)


def recipe(m, rid):
    return next((r for r in (m or {}).get("recipes", []) if r["id"] == rid), None)


def load(mid, ed, mp, **kw):
    body = {"model": mid}
    if ed is not None: body["engine_dir"] = str(ed)
    if mp is not None: body["model_path"] = str(mp)
    body.update(kw)
    return body


def same_path(a, b):
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(str(b)))


ED = make_engine_dir("engine")
MD = make_model_dir("model")
cat_path = write_catalog("catalog.json", catalog())

# ======================= server 1: the main flow =======================
p = start([cat_path])
try:
    s, v = req("GET", "/models/catalog?all=1")
    check("GET /models/catalog?all=1 200 with host and sources", s == 200 and v.get("host", {}).get("os") == HOST_OS and v.get("sources") == [cat_path], (s, str(v)[:200]))
    m = cat_model(v, "m-ok")
    check("catalog lists the model with all recipes", m and [r["id"] for r in m["recipes"]] == ["fake-gpu", "fake-ok", "fake-vram"], m)
    check("incompatible recipe has compatible=false and a reason", recipe(m, "fake-gpu")["compatible"] is False and "GPU" in recipe(m, "fake-gpu").get("reason", ""), recipe(m, "fake-gpu"))
    check("default_recipe skips the incompatible first recipe", m["default_recipe"] == "fake-ok", m.get("default_recipe"))
    r = recipe(m, "fake-ok")
    check("recipe shows its engine package, no install state", r["package"] == "fakepkg" and r["package_version"] == "1.0" and "needs_install" not in r and "fetched" not in r, r)
    n_files = len(CK_FILES) + 1
    n_bytes = sum(len(d) for _, d in CK_FILES) + 123
    check("recipe shows the assets as totals only (engine file + checkpoint files, known bytes)", r["assets"] == {"files": n_files, "bytes": n_bytes}, r["assets"])
    ml = recipe(cat_model(v, "m-llama"), "llama-new")
    if BUILD0:
        check("build 0 (no git history): the minimum build of a builtin recipe is not enforced", ml and ml["compatible"] is True, ml)
    else:
        check("llama recipe needing a newer build is incompatible", ml and ml["compatible"] is False and "llama.cpp" in ml["reason"], ml)
    check("builtin llama engine_status is builtin", recipe(cat_model(v, "m-llama"), "llama-ok")["engine_status"] == "builtin", recipe(cat_model(v, "m-llama"), "llama-ok"))
    mr = cat_model(v, "m-ram")
    check("ram_mb_min above the host RAM makes the recipe incompatible, with a RAM reason",
          recipe(mr, "ram-huge")["compatible"] is False and "RAM" in recipe(mr, "ram-huge").get("reason", ""), recipe(mr, "ram-huge"))
    check("ram_mb_min below the host RAM is compatible", recipe(mr, "ram-small")["compatible"] is True, recipe(mr, "ram-small"))
    s, v2 = req("GET", "/models/catalog")
    m2 = cat_model(v2, "m-ok")
    check("without all=1 only compatible recipes are listed, each engine shows only its best one",
          m2 and [r["id"] for r in m2["recipes"] if r["engine"] == "fake"] == ["fake-ok"], m2)
    s, v3 = req("GET", "/models/catalog?vram_mb=1000")
    check("?vram_mb= overrides the host VRAM (fake-vram becomes incompatible)", recipe(cat_model(v3, "m-ok"), "fake-vram") is None, cat_model(v3, "m-ok"))
    s, b = req("GET", "/models/catalog?vram_mb=abc"); check("bad vram_mb -> 400", s == 400, (s, b))

    # the full asset list of one recipe
    s, a = req("GET", "/models/catalog?model=m-ok&recipe=fake-ok&assets=1")
    r = recipe(cat_model(a, "m-ok"), "fake-ok") or {}
    ast = r.get("assets", {})
    check("?model=&recipe=&assets=1 gives only that recipe, with the full asset list", s == 200 and len(a["data"]) == 1 and len(a["data"][0]["recipes"]) == 1 and ast.get("files") == n_files, (s, str(a)[:300]))
    eng = ast.get("engine") or {}
    check("assets.engine lists the package file with url, sha256, size and how to expand it",
          eng.get("id") == "engine:fakepkg@1.0" and eng["files"] == [{"path": "fakepkg.tgz", "url": "https://example.com/fakepkg.tgz", "sha256": sha("b"), "size": 123}]
          and eng.get("expand") == {"archive": "tar.gz", "exe": EXE_REL, "exe_sha256": hashlib.sha256(ENGINE_PY.encode()).hexdigest()}, eng)
    ck = ast.get("checkpoint") or {}
    check("assets.checkpoint is the repo at a pinned commit with its totals, manifest hash and the required files (derived url, size, sha256)",
          ck.get("revision") == REV1 and ck.get("repo") == "org/ck" and ck.get("files") == len(CK_FILES)
          and ck.get("bytes") == sum(len(d) for _, d in CK_FILES) and ck.get("manifest_sha256") == sha("d") and ck.get("extra") == []
          and ck["required"][0] == {"path": "weights/w.bin", "url": f"https://huggingface.co/org/ck/resolve/{REV1}/weights/w.bin", "size": 4, "sha256": sha("a")}, ck)
    check("a zero-byte required file is listed", any(f["path"] == "empty.lock" and f["size"] == 0 for f in ck["required"]), ck)
    s, a = req("GET", "/models/catalog?model=m-ok&recipe=fake-gpu&assets=1")
    r = recipe(cat_model(a, "m-ok"), "fake-gpu")
    check("an explicit recipe is shown even when it is incompatible", s == 200 and r and r["compatible"] is False, (s, a))
    s, b = req("GET", "/models/catalog?model=nope"); check("unknown model -> 404", s == 404, (s, b))
    s, b = req("GET", "/models/catalog?model=m-ok&recipe=nope"); check("unknown recipe -> 404", s == 404, (s, b))
    s, b = req("GET", "/models/catalog?recipe=fake-ok"); check("recipe without model -> 400", s == 400, (s, b))

    # the endpoints of the old download design are gone
    s, b = req("POST", "/models", {"model": "m-ok", "recipe": "fake-ok"})
    check("POST /models (download) -> 409 downloads_disabled", s == 409 and etype(b) == "downloads_disabled", (s, b))
    s, b = req("POST", "/models", {"model": "org/repo:Q4"})
    check("POST /models for a Hugging Face model is refused too", s == 409 and etype(b) == "downloads_disabled", (s, b))
    for method, path in (("GET", "/engines"), ("GET", "/packages"), ("POST", "/packages"), ("DELETE", "/packages?package=fakepkg")):
        check(f"{method} {path.split('?')[0]} is gone", req(method, path, {} if method == "POST" else None)[0] in (404, 405), req(method, path))

    # load: what the caller must give
    s, b = req("POST", "/models/load", {"model": "m-ok"})
    check("load without engine_dir -> 400 naming it", s == 400 and etype(b) == "invalid_request_error" and "engine_dir" in b["error"]["message"], (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, None))
    check("load without model_path -> 400 naming it", s == 400 and "model_path" in b["error"]["message"], (s, b))
    s, b = req("POST", "/models/load", load("m-ok", "relative/dir", MD))
    check("a relative engine_dir -> 400", s == 400 and "absolute" in b["error"]["message"], (s, b))
    s, b = req("POST", "/models/load", load("m-ok", str(ED) + os.sep + ".." + os.sep + "engine", MD))
    check("a path with .. -> 400 path_not_allowed", s == 400 and etype(b) == "path_not_allowed", (s, b))
    s, b = req("POST", "/models/load", load("m-ok", work / "no-such-dir", MD))
    check("an engine_dir that does not exist -> 400 path_not_found", s == 400 and etype(b) == "path_not_found", (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, work / "no-such-model"))
    check("a model_path that does not exist -> 400 path_not_found", s == 400 and etype(b) == "path_not_found", (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, ED / EXE_REL))
    check("a model_path that is a file -> 400 path_not_found", s == 400 and etype(b) == "path_not_found", (s, b))
    empty = work / "empty-engine"; empty.mkdir()
    s, b = req("POST", "/models/load", load("m-ok", empty, MD))
    check("an engine_dir without the engine program -> 400 exe_not_found", s == 400 and etype(b) == "exe_not_found", (s, b))
    # the program has to be the one the catalog pins: a fake program in a folder the caller picked is not started
    fake = make_engine_dir("fake-engine")
    with open(fake / EXE_REL, "ab") as fh:
        fh.write(b"\n# changed\n")
    s, b = req("POST", "/models/load?wait=1", load("m-ok", fake, MD))
    check("an engine program that differs from the catalog's exe_sha256 -> 409 engine_hash_mismatch, nothing started",
          s == 409 and etype(b) == "engine_hash_mismatch" and "expected" in b["error"]["message"], (s, b))
    s, m = req("GET", "/models")
    check("the refused load started no engine", not [x for x in m["data"] if x["id"] == "m-ok" and x["status"]["value"] != "unloaded"], m)
    (fake / EXE_REL).write_bytes(b"")
    s, b = req("POST", "/models/load?wait=1", load("m-ok", fake, MD))
    check("an empty program file is refused the same way", s == 409 and etype(b) == "engine_hash_mismatch", (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, make_model_dir("model-missing", skip=("model.cfg", "weights/w.bin"))))
    check("missing checkpoint files -> 409 assets_incomplete listing them", s == 409 and etype(b) == "assets_incomplete" and "model.cfg" in b["error"].get("missing", ""), (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, make_model_dir("model-size", wrong_size=("weights/w.bin",))))
    check("a checkpoint file with the wrong size (a partial download) -> 409 assets_incomplete", s == 409 and etype(b) == "assets_incomplete" and "weights/w.bin" in b["error"].get("missing", ""), (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, MD, recipe="fake-gpu"))
    check("explicit incompatible recipe -> 400 recipe_not_compatible", s == 400 and etype(b) == "recipe_not_compatible", (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, MD, recipe="nope"))
    check("unknown recipe -> 404", s == 404, (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, MD, engine="nope"))
    check("pin to an engine with no recipe -> 400", s == 400 and etype(b) == "recipe_not_compatible", (s, b))
    s, b = req("POST", "/models/load", {"model": "nothing-here"})
    check("unknown model still gets the plain 404", s == 404, (s, b))
    s, b = req("POST", "/models/load", {"model": "m-ok", "engine_dir": 5, "model_path": str(MD)})
    check("a non-string engine_dir -> 400", s == 400, (s, b))
    check("nothing was started by the rejected loads", model("m-ok") is None)

    # load: the engine starts from the folders
    s, b = req("POST", "/models/load", load("m-ok", ED, MD))
    check("POST /models/load picks the best compatible recipe", s == 200 and b.get("recipe") == "fake-ok" and b.get("engine") == "fake", (s, b))
    check("recipe model reaches loaded", wait_loaded("m-ok"))
    mm = model("m-ok")
    argv = mm.get("argv", []) if mm else []
    check("GET /models lists it as spawned with engine and artifact", mm and mm.get("source") == "spawned" and mm.get("engine") == "fake" and mm.get("artifact") == "org/m-ok", mm)
    check("the engine got {exe} inside engine_dir, {model_path} and {engine_dir}",
          "--model-path" in argv and same_path(argv[argv.index("--model-path") + 1], MD) and "--engine-dir" in argv and same_path(argv[argv.index("--engine-dir") + 1], ED), argv)
    check("recipe args are appended and no revision or fetch arguments are added", "--extra" in argv and "--revision" not in argv, argv)
    s, b = req("POST", "/v1/chat/completions", {"model": "m-ok", "messages": [{"role": "user", "content": "hi"}]})
    check("chat is proxied to the recipe's engine", s == 200 and "org/m-ok" in json.dumps(b), (s, b))
    s, b = req("POST", "/models/load", load("m-ok", ED, MD))
    check("load of a running recipe model -> 400", s == 400, (s, b))
    s, b = req("POST", "/models/unload?wait=1", {"model": "m-ok"})
    check("unload recipe model", s == 200, (s, b))

    # reload: the choices of the last recipe load are kept in memory
    s, b = req("POST", "/models/load?wait=1", {"model": "m-ok"})
    check("a plain reload (no paths) reuses the folders and the recipe of the last load", s == 200 and b.get("recipe") == "fake-ok", (s, b))
    argv = (model("m-ok") or {}).get("argv", [])
    check("the reload gave the engine the same model_path", "--model-path" in argv and same_path(argv[argv.index("--model-path") + 1], MD), argv)
    req("POST", "/models/unload?wait=1", {"model": "m-ok"})
    MD2 = make_model_dir("model2")
    s, b = req("POST", "/models/load?wait=1", {"model": "m-ok", "model_path": str(MD2)})
    check("a reload may name a new model_path; the recipe stays", s == 200 and b.get("recipe") == "fake-ok", (s, b))
    argv = (model("m-ok") or {}).get("argv", [])
    check("the engine got the new model_path and the old engine_dir", same_path(argv[argv.index("--model-path") + 1], MD2) and same_path(argv[argv.index("--engine-dir") + 1], ED), argv)
    req("POST", "/models/unload?wait=1", {"model": "m-ok"})
    shutil.rmtree(MD2)
    s, b = req("POST", "/models/load", {"model": "m-ok"})
    check("a reload after the files were deleted -> 409 assets_incomplete or path_not_found (nothing is fetched)", s in (400, 409) and etype(b) in ("assets_incomplete", "path_not_found"), (s, b))

    # per-load limits
    s, v = req("GET", "/models/catalog")
    lim = recipe(cat_model(v, "m-ok"), "fake-ok").get("limits", {})
    check("catalog shows limits with default and max", lim.get("max_concurrency") == {"supported": True, "default": 4, "max": 8} and lim.get("n_ctx") == {"supported": True, "max": 65536}, lim)
    check("an engine without templates reports unsupported", recipe(cat_model(v, "m-plain"), "plain-1")["limits"]["n_ctx"] == {"supported": False}, v)
    s, b = req("POST", "/models/load", load("m-ok", ED, MD, n_ctx=4096, max_concurrency=2))
    check("load with n_ctx and max_concurrency", s == 200, (s, b))
    check("limited model reaches loaded", wait_loaded("m-ok"))
    argv = (model("m-ok") or {}).get("argv", [])
    check("{gpus} is filled in (\"0\" when the probe finds no matching GPU)", "--gpus" in argv and argv[argv.index("--gpus") + 1].replace(",", "").isdigit(), argv)
    check("n_ctx is appended", "--ctx-size" in argv and argv[argv.index("--ctx-size") + 1] == "4096", argv)
    check("max_concurrency replaces the recipe's own value (flag appears once)", argv.count("--max-concurrency") == 1 and argv[argv.index("--max-concurrency") + 1] == "2" and "--extra" in argv, argv)
    req("POST", "/models/unload?wait=1", {"model": "m-ok"})
    s, b = req("POST", "/models/load?wait=1", {"model": "m-ok"})
    argv = (model("m-ok") or {}).get("argv", [])
    check("a plain reload keeps the limits of the last load", s == 200 and "--ctx-size" in argv and argv[argv.index("--ctx-size") + 1] == "4096", (s, argv))
    req("POST", "/models/unload?wait=1", {"model": "m-ok"})
    s, b = req("POST", "/models/load", {"model": "m-ok", "n_ctx": 1000000})
    check("n_ctx above the recipe maximum -> 400", s == 400 and etype(b) == "invalid_request_error", (s, b))
    s, b = req("POST", "/models/load", {"model": "m-ok", "max_concurrency": 99})
    check("max_concurrency above the recipe maximum -> 400", s == 400, (s, b))
    s, b = req("POST", "/models/load", {"model": "m-ok", "n_ctx": -5})
    check("non-positive n_ctx -> 400", s == 400, (s, b))
    s, b = req("POST", "/models/load", {"model": "m-ok", "n_ctx": "big"})
    check("non-integer n_ctx -> 400", s == 400, (s, b))
    s, b = req("POST", "/models/load", load("m-plain", ED, MD, n_ctx=4096))
    check("engine without ctx_args -> 400 unsupported_parameter", s == 400 and etype(b) == "unsupported_parameter", (s, b))
    check("a rejected limit starts nothing", model("m-ok") is None or model("m-ok")["status"]["value"] != "loaded")

    # another checkpoint of another model
    s, b = req("POST", "/models/load", load("m-two", ED, MD))
    check("a model whose checkpoint lists other files -> 409 when model_path lacks them", s == 409 and etype(b) == "assets_incomplete" and "other.bin" in b["error"].get("missing", ""), (s, b))

    # load with ?wait=1: the call itself says whether the engine came up
    t0 = time.time()
    s, b = req("POST", "/models/load?wait=1", load("m-slow", ED, MD))
    st = model("m-slow") and model("m-slow")["status"]["value"]
    check("load?wait=1 returns 200 only once the model is loaded", s == 200 and st == "loaded" and time.time() - t0 >= 1.0, (s, b, st, time.time() - t0))
    req("POST", "/models/unload?wait=1", {"model": "m-slow"})
    s, b = req("POST", "/models/load", load("m-slow", ED, MD, recipe="slow-1"))
    st = model("m-slow") and model("m-slow")["status"]["value"]
    check("load without wait returns 200 while the engine is still starting", s == 200 and st == "loading", (s, b, st))
    wait_loaded("m-slow")
    req("POST", "/models/unload?wait=1", {"model": "m-slow"})
    t0 = time.time()
    s, b = req("POST", "/models/load?wait=1", load("m-hang", ED, MD))
    e = b.get("error", {})
    check("load?wait=1 of an engine that misses its ready timeout -> 504 model_load_timeout, not the kill's exit code", s == 504 and e.get("type") == "model_load_timeout" and "2 s" in e.get("message", ""), (s, b))
    check("the timeout is answered after the ready timeout, not 30 s later", time.time() - t0 < 25, time.time() - t0)
    check("the timed-out model shows failed with failure model_load_timeout", (model("m-hang") or {}).get("status", {}).get("failure") == "model_load_timeout", model("m-hang"))
    s, b = req("POST", "/models/load", {"model": "m-hang", "ready_timeout_s": 0})
    check("a reload with ready_timeout_s 0 is accepted and echoes it", s == 200 and b.get("ready_timeout_s") == 0, (s, b))
    time.sleep(4)  # the engine's own timeout is 2 s
    st = (model("m-hang") or {}).get("status", {})
    check("with ready_timeout_s 0 the model is still loading after the engine's 2 s timeout", st.get("value") == "loading" and not st.get("failed"), st)
    req("POST", "/models/unload?wait=1", {"model": "m-hang"})
    s, b = req("POST", "/models/load?wait=1", load("m-slow", ED, MD, ready_timeout_s=1))
    e = b.get("error", {})
    check("ready_timeout_s 1 overrides the engine's 30 s (the engine needs 1.5 s) -> 504 naming 1 s", s == 504 and e.get("type") == "model_load_timeout" and "1 s" in e.get("message", ""), (s, b))
    s, b = req("POST", "/models/load", {"model": "m-slow", "ready_timeout_s": -1})
    check("a negative ready_timeout_s is a 400", s == 400 and etype(b) == "invalid_request_error", (s, b))
    s, b = req("POST", "/models/load?wait=1", load("m-die", ED, MD))
    e = b.get("error", {})
    check("load?wait=1 of an engine that exits -> 500 model_load_failed with the exit code", s == 500 and e.get("type") == "model_load_failed" and e.get("exit_code") == "7", (s, b))
    check("the failure carries the engine's last output", "cannot start, boom" in e.get("log_tail", ""), e)
    check("the failed model shows failed with the same exit code", (model("m-die") or {}).get("status", {}).get("failed") is True and model("m-die")["status"].get("exit_code") == 7, model("m-die"))
    s, b = req("POST", "/models/load?wait=1", load("m-ok", ED, MD, recipe="fake-ok", n_ctx=100000000))
    check("a load rejected before it starts is the normal 400 with wait=1", s == 400 and etype(b) == "invalid_request_error", (s, b))

    # publisher flags: the recipe's own args carry them, nothing is added by the router
    s, b = req("POST", "/models/load", load("m-pub", ED, MD))
    check("a recipe whose args carry the publisher flags loads at once", s == 200, (s, b))
    check("publisher model reaches loaded", wait_loaded("m-pub"))
    argv = (model("m-pub") or {}).get("argv", [])
    check("the recipe's approve flags reach the engine command line", "--approve-key" in argv and "fp-123" in argv and "--accept-publisher" in argv and "acme" in argv, argv)
    req("POST", "/models/unload?wait=1", {"model": "m-pub"})
finally:
    stop(p)

# ======================= server 2: --allowed-root =======================
allowed = work / "allowed"; allowed.mkdir()
inside_ed = allowed / "engine"; shutil.copytree(ED, inside_ed)
inside_md = allowed / "model"; shutil.copytree(MD, inside_md)
p = start([cat_path], ["--allowed-root", str(allowed)])
try:
    s, b = req("POST", "/models/load", load("m-ok", ED, MD))
    check("--allowed-root: folders outside the root -> 400 path_not_allowed", s == 400 and etype(b) == "path_not_allowed", (s, b))
    s, b = req("POST", "/models/load", load("m-ok", inside_ed, MD))
    check("--allowed-root: a model_path outside the root -> 400 path_not_allowed", s == 400 and etype(b) == "path_not_allowed" and "model_path" in b["error"]["message"], (s, b))
    link = allowed / "escape"
    made = False
    try:
        if WIN:
            made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(MD)], capture_output=True).returncode == 0
        else:
            os.symlink(MD, link); made = True
    except OSError:
        made = False
    if made:
        s, b = req("POST", "/models/load", load("m-ok", inside_ed, link))
        check("--allowed-root: a link inside the root that points outside is refused (links are resolved)", s == 400 and etype(b) == "path_not_allowed", (s, b))
    else:
        print("SKIP link escape test: cannot create a link here")
    s, b = req("POST", "/models/load", load("m-ok", inside_ed, inside_md))
    check("--allowed-root: folders inside the root load", s == 200 and wait_loaded("m-ok"), (s, b))
    req("POST", "/models/unload?wait=1", {"model": "m-ok"})
finally:
    stop(p)
bp = start([cat_path], ["--allowed-root", "relative/root"], expect_start=False)
check("--allowed-root must be absolute", bp.returncode not in (None, 0) and "absolute" in open(bp.logfile).read(), (bp.returncode, open(bp.logfile).read()[-300:]))

# ======================= server 3: invalid catalogs stop the server =======================
for label, mutate, needle in [
    ("a package file without sha256", lambda c: c["packages"]["fakepkg"]["artifacts"][0].pop("sha256"), "sha256"),
    ("a package file with a short sha256", lambda c: c["packages"]["fakepkg"]["artifacts"][0].update(sha256="abc"), "sha256"),
    ("a plain http package url", lambda c: c["packages"]["fakepkg"]["artifacts"][0].update(url="http://example.com/x.tgz"), "https"),
    ("a package exe that escapes", lambda c: c["packages"]["fakepkg"]["artifacts"][0].update(exe="../x.py"), "exe"),
    ("a package artifact without exe_sha256", lambda c: c["packages"]["fakepkg"]["artifacts"][0].pop("exe_sha256"), "exe_sha256"),
    ("a package artifact with a short exe_sha256", lambda c: c["packages"]["fakepkg"]["artifacts"][0].update(exe_sha256="abc"), "exe_sha256"),
    ("a recipe with an unknown engine", lambda c: c["models"][0]["recipes"][1].update(engine="nope"), "unknown engine"),
    ("a recipe without a checkpoint", lambda c: c["models"][0]["recipes"][1].pop("checkpoint"), "checkpoint"),
    ("a recipe with an unknown checkpoint", lambda c: c["models"][0]["recipes"][1].update(checkpoint="nope"), "checkpoint"),
    ("a recipe whose entry is not a file of its checkpoint", lambda c: c["models"][0]["recipes"][1].update(entry="nope.safetensors"), "entry"),
    ("a checkpoint pinned to a branch, not a commit", lambda c: c["checkpoints"]["ck"].update(revision="main"), "40 character commit id"),
    ("a checkpoint with a short commit id", lambda c: c["checkpoints"]["ck"].update(revision="abc123"), "40 character commit id"),
    ("a checkpoint file without sha256", lambda c: c["checkpoints"]["ck"]["required"][0].pop("sha256"), "sha256"),
    ("a checkpoint file without a size", lambda c: c["checkpoints"]["ck"]["required"][0].pop("size"), "size"),
    ("a checkpoint file path that escapes", lambda c: c["checkpoints"]["ck"]["required"][0].update(path="../evil"), "relative"),
    ("a checkpoint file path that is absolute", lambda c: c["checkpoints"]["ck"]["required"][0].update(path="/etc/passwd"), "relative"),
    ("a checkpoint with no required files", lambda c: c["checkpoints"]["ck"].update(required=[]), "no required files"),
    ("a checkpoint without the repo totals", lambda c: c["checkpoints"]["ck"].pop("bytes"), "bytes"),
    ("a checkpoint without a manifest hash", lambda c: c["checkpoints"]["ck"].pop("manifest_sha256"), "manifest_sha256"),
    ("a checkpoint with a short manifest hash", lambda c: c["checkpoints"]["ck"].update(manifest_sha256="abc"), "manifest_sha256"),
    ("a checkpoint file with a plain http url", lambda c: c["checkpoints"]["ck"]["required"][0].update(url="http://example.com/x"), "https"),
    ("a checkpoint file with its own unpinned revision", lambda c: c["checkpoints"]["ck"]["required"][0].update(revision="main"), "commit id"),
    ("an extra file without a repo commit", lambda c: c["checkpoints"]["ck"].update(extra=[{"path": "p.json", "size": 1, "sha256": sha("e"), "repo": "org/o", "revision": "main"}]), "commit id"),
    ("an unsupported schema", lambda c: c.update(schema=2), "schema"),
]:
    c = catalog(); mutate(c)
    bp = start([write_catalog("invalid.json", c)], expect_start=False)
    log = open(bp.logfile).read()
    check(f"invalid catalog ({label}) stops the server naming the problem", bp.returncode not in (None, 0) and needle in log, (bp.returncode, log[-300:]))
bp = start([str(work / "does-not-exist.json")], expect_start=False)
check("a missing catalog file stops the server", bp.returncode not in (None, 0) and "cannot open catalog" in open(bp.logfile).read())
c = catalog(); c["checkpoints"]["ck"]["extra"] = [{"path": "draft/d.bin", "size": 3, "sha256": sha("e"), "repo": "org/other", "revision": REV2}]
p = start([write_catalog("filepin.json", c)])
try:
    s, a = req("GET", "/models/catalog?model=m-ok&recipe=fake-ok&assets=1")
    asx = a["data"][0]["recipes"][0]["assets"]
    f0 = asx["checkpoint"]["extra"][0]
    check("an extra file comes from another repo and commit, with its url", f0["url"] == f"https://huggingface.co/org/other/resolve/{REV2}/draft/d.bin", f0)
    check("extra files count in the recipe's totals", asx["files"] == len(CK_FILES) + 2 and asx["bytes"] == sum(len(d) for _, d in CK_FILES) + 123 + 3, asx["files"])
    s, b = req("POST", "/models/load", load("m-ok", ED, MD, recipe="fake-ok"))
    check("an extra file is checked too: load without it -> 409 assets_incomplete naming it", s == 409 and "draft/d.bin" in b["error"].get("missing", ""), (s, b))
finally:
    stop(p)

# ======================= server 4: layered catalogs and the API key =======================
c = catalog(); c["packages"]["fakepkg"]["artifacts"][0]["exe_sha256"] = c["packages"]["fakepkg"]["artifacts"][0]["exe_sha256"].upper()
p = start([write_catalog("upper-pin.json", c)])
try:
    s, b = req("POST", "/models/load?wait=1", load("m-ok", ED, MD))
    check("an exe_sha256 written in upper case still matches the program", s == 200, (s, b))
finally:
    stop(p)

extra_cat = {"schema": 1, "checkpoints": {"ck-x": checkpoint(REV2)}, "models": [{"name": "m-ok", "display_name": "Later name", "modalities": ["image"], "recipes": [
    {"id": "layer-recipe", "engine": "llama", "artifact": "org/b", "checkpoint": "ck-x"},
    {"id": "fake-ok", "engine": "fake", "artifact": "org/overridden", "checkpoint": "ck", "requires": {"os": [HOST_OS]}}]},
    {"name": "m-extra", "recipes": [{"id": "x1", "engine": "llama", "artifact": "org/d", "checkpoint": "ck-x"}]}]}
p = start([cat_path, write_catalog("extra.json", extra_cat)], ["--api-key", "k1"])
try:
    s, b = req("GET", "/models/catalog?all=1")
    check("catalog endpoint needs the API key", s == 401, (s, b))
    s, v = req("GET", "/models/catalog?all=1", key="k1")
    m = cat_model(v, "m-ok")
    check("layered catalogs merge recipes of the same model", m and "layer-recipe" in [r["id"] for r in m["recipes"]] and "fake-gpu" in [r["id"] for r in m["recipes"]], m)
    check("a recipe id in the later file replaces the earlier one", recipe(m, "fake-ok")["engine"] == "fake" and len([r for r in m["recipes"] if r["id"] == "fake-ok"]) == 1, m)
    check("a model only in the later file is added", cat_model(v, "m-extra") is not None)
    check("a checkpoint only in the later file is usable", recipe(m, "layer-recipe")["assets"]["files"] == len(CK_FILES), recipe(m, "layer-recipe"))
    check("a model field only in the later file is added", m.get("display_name") == "Later name", m)
    check("a model field in both files keeps the first file's value", m.get("modalities") == ["text"], m)
    check("POST /models/load needs the API key", req("POST", "/models/load", load("m-ok", ED, MD))[0] == 401)
    s, b = req("POST", "/models/load", load("m-ok", ED, MD), key="k1")
    check("POST /models/load works with the key", s == 200 and wait_loaded("m-ok") is False or s == 200, (s, b))
    req("POST", "/models/unload?wait=1", {"model": "m-ok"}, key="k1")
finally:
    stop(p)

# ======================= server 5: no catalog -> the endpoints are absent, plain behavior stays =======================
p = start([])
try:
    check("without a catalog /models/catalog is not served", req("GET", "/models/catalog")[0] in (404, 405), req("GET", "/models/catalog"))
    check("plain POST /models/load still answers 404 for an unknown model", req("POST", "/models/load", {"model": "x"})[0] == 404)
finally:
    stop(p)

# ======================= the real catalog: shape only =======================
flare_path = str(HERE.parent.parent / "tools" / "shim" / "catalogs" / "catalog.flare.json")
p = start([flare_path])
try:
    s, v = req("GET", "/models/catalog?all=1")
    names = [m["name"] for m in v.get("data", [])]
    check("the real Flare catalog loads", s == 200 and {"qwen4-35b-a3b", "deepseek-v4.1-flash", "amazon-ergo"} <= set(names), (s, names[:5]))
    check("every real recipe is a HyperFlare recipe (llama.cpp recipes are not shipped)", all(r["engine"] == "hyperflare" for m in v["data"] for r in m["recipes"]), v)
    fl = [r for m in v["data"] for r in m["recipes"]]
    check("real Flare recipes: concurrency settable, context not", fl and all(r["limits"]["max_concurrency"]["supported"] and not r["limits"]["n_ctx"]["supported"] for r in fl), fl[:1])
    check("real Flare recipes pass no concurrency flag by default (Flare picks it), so they report no default", all("default" not in r["limits"]["max_concurrency"] for r in fl), [r["limits"] for r in fl][:2])
    check("every real recipe lists its engine package and a checkpoint with files and bytes", all(r["assets"]["files"] > 1 and r["assets"]["bytes"] > 10**9 for r in fl), [r["assets"] for r in fl])
    s, a = req("GET", "/models/catalog?model=qwen4-35b-a3b&recipe=hyperflare-gb202-tp1&assets=1")
    ast = a["data"][0]["recipes"][0]["assets"]
    ck = ast["checkpoint"]
    check("real Qwen4 gb202 checkpoint is pinned to a 40 character commit, has a 64 character manifest hash, and its required files have sha256",
          re.fullmatch(r"[0-9a-f]{40}", ck["revision"]) and re.fullmatch(r"[0-9a-f]{64}", ck["manifest_sha256"])
          and all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["size"] >= 0 for f in ck["required"]), ck["revision"])
    check("real Qwen4 gb202 checkpoint requires the core and the publisher file and has nothing extra",
          [f["path"] for f in ck["required"]] == ["model.safetensors", "publisher.json"] and ck["extra"] == [], ck["required"])
    check("real Qwen4 gb202 checkpoint is the gb202-beta branch of nvidia/Qwen4-35B-A3B-FP4-Local: 82 files, 93,968,261,581 bytes (87.5 GiB; no *.md or .gitattributes)",
          ck["repo"] == "nvidia/Qwen4-35B-A3B-FP4-Local" and ck["files"] == 82 and ck["bytes"] == 93968261581, (ck["repo"], ck["files"], ck["bytes"]))
    check("the real catalog file stays small: no per-file list of the big repos", len((HERE.parent.parent / "tools" / "shim" / "catalogs" / "catalog.flare.json").read_bytes()) < 60000, len((HERE.parent.parent / "tools" / "shim" / "catalogs" / "catalog.flare.json").read_bytes()))
    check("real engine asset: a zip with a sha256 and size, expanded so that flare/flare.exe exists (Windows)",
          ast["engine"] is not None and all(len(f["sha256"]) == 64 for f in ast["engine"]["files"]) and ast["engine"]["expand"]["exe"].startswith("flare/"), ast["engine"])
    print("  host sees:", [(m["name"], r["id"], r["compatible"]) for m in v["data"] for r in m["recipes"]])
finally:
    stop(p)

# ======================= Spark memory gates =======================
# usable memory is 80% of host RAM: 32 GB SKU ~26,200 MB, 48 GB ~39,300, 64 GB ~52,400, 128 GB ~104,800
flare_cat = json.loads((HERE.parent.parent / "tools" / "shim" / "catalogs" / "catalog.flare.json").read_text(encoding="utf-8"))
def flare_recipe(model_name, rid):
    return next(r for m in flare_cat["models"] if m["name"] == model_name for r in m["recipes"] if r["id"] == rid)
check("Qwen4 hyperflare-gb202-tp1 is capped at 8 concurrent requests",
      flare_recipe("qwen4-35b-a3b", "hyperflare-gb202-tp1").get("limits", {}).get("max_concurrency", {}).get("max") == 8)
check("the Flare package is 0.7.10 and every artifact url names v0.7.10",
      flare_cat["packages"]["hyperflare"]["version"] == "0.7.10" and all("/v0.7.10/" in a["url"] for a in flare_cat["packages"]["hyperflare"]["artifacts"]),
      flare_cat["packages"]["hyperflare"]["version"])
_q4s = flare_recipe("qwen4-35b-a3b", "hyperflare-gb10")
check("every Flare gb10 recipe says its GPU is integrated", all(flare_recipe(m, "hyperflare-gb10")["requires"]["gpu"].get("integrated") is True for m in ("qwen4-35b-a3b",)))
# Flare needs at least 22.94 GiB (about 23,490 MiB) for the Qwen4 gb10 core resident in memory; a 32 GB Spark has about 26,200 MB usable
check("Qwen4 has a Spark recipe (32 GB and up): gb10 platform, floor above Flare's 23,490 MiB minimum and within the 26,200 MB a 32 GB Spark has",
      _q4s["requires"]["gpu"]["platform"] == ["gb10"] and 23490 < _q4s["requires"]["vram_mb_min"] <= 26200, _q4s["requires"])
check("every Flare package artifact pins the sha256 of its engine program",
      all(re.fullmatch(r"[0-9a-f]{64}", a.get("exe_sha256", "")) for a in flare_cat["packages"]["hyperflare"]["artifacts"]), [a.get("exe_sha256") for a in flare_cat["packages"]["hyperflare"]["artifacts"]])
eng = flare_cat["engines"]["hyperflare"]
check("the Flare command runs offline from the model folder with its own publisher file, and has no fetch, cache or token arguments",
      "--offline" in eng["cmd"] and "{model_path}/{entry}" in eng["cmd"] and "{model_path}/publisher.json" in eng["cmd"]
      and not {"fetch", "fetch_progress", "token_args", "revision_args"} & set(eng) and "--core-cache" not in eng["cmd"] and "--cache-dir" not in eng["cmd"], eng)

# every Flare recipe can start offline: its entry file and the publisher file are in its checkpoint, at a pinned commit
for m in flare_cat["models"]:
    for r in m["recipes"]:
        ck = flare_cat["checkpoints"][r["checkpoint"]]
        listed = ck["required"] + ck.get("extra", [])
        paths = {f["path"] for f in listed}
        fixed = re.fullmatch(r"[0-9a-f]{64}", ck["manifest_sha256"]) and all(
            re.fullmatch(r"[0-9a-f]{40}", f.get("revision", ck["revision"])) and len(f["sha256"]) == 64 for f in listed)
        check(f"{m['name']}/{r['id']}: entry {r.get('entry', 'model.safetensors')} and publisher.json are checkpoint files, all pinned",
              r.get("entry", "model.safetensors") in paths and "publisher.json" in paths and fixed, sorted(paths)[:3])

# the NVIDIA cores are signed by the nvidia publisher: every recipe approves that publisher and the sha256 of its public key
_NV_FP = "52e4c188fa5bb630f1b78711d416b7ea2ad91fdbc8f6f10abf873682e2e58fa6"
for m in flare_cat["models"]:
    for r in m["recipes"]:
        a = r.get("args", [])
        check(f"{m['name']}/{r['id']}: --dangerously-approve-key is the nvidia publisher key and --dangerously-accept-publisher is nvidia",
              a[a.index("--dangerously-approve-key") + 1:][:1] == [_NV_FP] and a[a.index("--dangerously-accept-publisher") + 1:][:1] == ["nvidia"], a)
        check(f"{m['name']}/{r['id']}: needs flare 0.7.10 or newer", r["package_min_version"] == "0.7.10", r["package_min_version"])
for mname in ("deepseek-v4.1-flash", "amazon-ergo"):
    g3 = flare_recipe(mname, "hyperflare-gb300")["requires"]
    check(f"{mname} gb300 recipe is for GB300 on ARM64, Linux and Windows, and needs at least 240,000 MB of device memory and host memory to map the rest",
          g3["gpu"]["platform"] == ["gb300"] and g3.get("arch") == ["aarch64"] and set(g3["os"]) == {"linux", "windows"}
          and g3.get("vram_mb_min", 0) >= 240000 and g3.get("ram_mb_min", 0) >= 300000, g3)
check("DeepSeek and Ergo run from the nvidia cores, one checkpoint each",
      flare_cat["checkpoints"]["deepseek-v4.1-flash/hyperflare-gb300"]["repo"] == "nvidia/DeepSeek-V4.1-Flash-1214-FP4-Local"
      and flare_cat["checkpoints"]["amazon-ergo/hyperflare-gb300"]["repo"] == "nvidia/Amazon-Ergo-FP4-Local")

print("\n%d/%d passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)

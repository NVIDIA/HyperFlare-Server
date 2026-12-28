#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Freeze what a recipe downloads: pin Hugging Face repos to commits and list every file with size and sha256.

Usage: python pin_assets.py [--skip-unreachable] CATALOG.json [CATALOG.json ...]      (each file is rewritten in place)
--skip-unreachable drops a recipe whose repo answers 401, 403 or 404 (private, gated or gone) and lists it; without
it the script stops at the first such recipe and writes nothing.

The server never downloads. The caller fetches the files the catalog lists, so the catalog has to name them
exactly. For every recipe this script:
  * resolves the repo (a branch, a tag, or the newest commit) to a 40 character commit id,
  * lists the files at that commit with the Hugging Face tree API (size and sha256 of each file; a file that is
    not stored in LFS is downloaded once and hashed),
  * writes the totals of the repo (files, bytes), a manifest_sha256 over its file list, and the few files the
    server checks (required: the recipe's "entry", default model.safetensors, and publisher.json) under the top
    level "checkpoints", and points the recipe at them with "checkpoint". The agent downloads the whole repo at the
    commit; the catalog does not list every file,
  * adds the size of each package download that has none (HEAD request),
  * adds "exe_sha256" to each package artifact: the sha256 of the engine program inside the archive (recomputed on every
    run, so it always belongs to the archive named by the artifact). The server checks it before it starts the engine.

A recipe names a repo in "artifact" and a branch, tag or commit in "revision" (HyperFlare). The whole repo at that
commit is listed, except *.md and .gitattributes. After pinning, "artifact" and "revision" are removed from the
recipe (the repo and commit live in the checkpoint).
A recipe that already has "checkpoint" is left alone.
Needs network. A token for private repos is read from HF_TOKEN.
"""
import hashlib, json, os, re, sys, urllib.error, urllib.parse, urllib.request

HF = "https://huggingface.co"
SKIP = re.compile(r"(^|/)(\.gitattributes|README\.md|[^/]*\.md)$")
_tree, _head = {}, {}


class Unreachable(Exception):
    pass


def hf_reason(code):
    """Why Hugging Face refused. It answers 401 both for a private repo and for one that does not exist, so without a
    token the two cannot be told apart; say what is known."""
    if code in (401, 403):
        if os.environ.get("HF_TOKEN"):
            return "the HF_TOKEN in use has no access to this repo, or the repo does not exist"
        return "needs a Hugging Face token (HF_TOKEN is not set): private or gated repo, or the repo does not exist"
    if code == 404:
        return "the pinned commit or file was not found"
    return "unexpected answer"


def get(url, method="GET"):
    h = {"User-Agent": "pin_assets"}
    if os.environ.get("HF_TOKEN") and url.startswith(HF):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers=h, method=method), timeout=120)
    except urllib.error.HTTPError as e:
        msg = f"{method} {url}: HTTP {e.code} {e.reason}" + (f": {hf_reason(e.code)}" if url.startswith(HF) else "")
        if e.code in (401, 403, 404):
            raise Unreachable(msg)
        sys.exit(msg)


def head_sha(repo, rev):
    key = (repo, rev)
    if key not in _head:
        q = urllib.parse.quote(rev, safe="")
        _head[key] = json.load(get(f"{HF}/api/models/{repo}/revision/{q}"))["sha"]
    return _head[key]


def tree(repo, sha):
    if (repo, sha) not in _tree:
        _tree[(repo, sha)] = {x["path"]: x for x in json.load(get(f"{HF}/api/models/{repo}/tree/{sha}?recursive=1")) if x["type"] == "file"}
    return _tree[(repo, sha)]


def sha256_of(repo, sha, path):
    h = hashlib.sha256()
    with get(f"{HF}/{repo}/resolve/{sha}/{urllib.parse.quote(path)}") as r:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def entry(repo, sha, x, path=None, source=None):
    e = {"path": path or x["path"], "size": x["size"], "sha256": x["lfs"]["oid"] if "lfs" in x else sha256_of(repo, sha, x["path"])}
    if source and source != e["path"]:
        e["source_path"] = source
    return e


def is_hex40(s):
    return bool(re.fullmatch(r"[0-9a-f]{40}", s))


def manifest_sha256(files):
    """sha256 of the repo's file list: one line "path<TAB>size<TAB>sha256" per file, sorted by path. An agent builds the
    same text from the repo's tree listing at the commit and compares, so the list itself need not be in the catalog."""
    text = "".join(f"{f['path']}\t{f['size']}\t{f['sha256']}\n" for f in sorted(files, key=lambda f: f["path"]))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repo_recipe(r):
    """A recipe whose artifact is a repo and whose revision is a branch (HyperFlare).
    The checkpoint is the whole repo at the commit: its totals and manifest hash, and the files the server checks
    ("required": the file the engine starts on, "entry" of the recipe, and publisher.json when the repo has it)."""
    repo, rev = r["artifact"], r.get("revision", "main")
    sha = rev if is_hex40(rev) else head_sha(repo, rev)
    files = [entry(repo, sha, x) for p, x in sorted(tree(repo, sha).items()) if not SKIP.search(p)]
    by_path = {f["path"]: f for f in files}
    want = [r.get("entry", "model.safetensors"), "publisher.json"]
    if want[0] not in by_path:
        sys.exit(f"{repo}@{sha[:12]}: no file {want[0]}; set \"entry\" on the recipe")
    required = [by_path[p] for p in want if p in by_path]
    ck = {"repo": repo, "revision": sha, "track": rev, "files": len(files), "bytes": sum(f["size"] for f in files),
          "manifest_sha256": manifest_sha256(files), "required": required}
    if "publisher.json" not in by_path:
        ck["_needs_publisher"] = True
    return ck


def add_package_sizes(cat):
    for name, p in cat.get("packages", {}).items():
        sets = [v.get("artifacts", []) for v in p["versions"].values()] if "versions" in p else [p.get("artifacts", [])]
        for arts in sets:
            for a in arts:
                for f in a.get("files", [a]):
                    url = f.get("url")
                    if not url or "size" in f:
                        continue
                    with get(url, "HEAD") as r:
                        f["size"] = int(r.headers["Content-Length"])


def add_exe_hashes(cat):
    """The server hashes the engine program before it starts it. For each package artifact that has "exe" and no
    "exe_sha256": download the archive, check it against the artifact's sha256, and hash the exe inside it
    (the archive is read in memory, nothing is unpacked to disk)."""
    import io, tarfile, zipfile
    for name, p in cat.get("packages", {}).items():
        sets = [v.get("artifacts", []) for v in p["versions"].values()] if "versions" in p else [p.get("artifacts", [])]
        for arts in sets:
            for a in arts:
                if "exe" not in a or "archive" not in a:
                    continue
                old = a.get("exe_sha256")  # always recomputed, so a new version never keeps the old program's hash
                with get(a["url"]) as r:
                    blob = r.read()
                if hashlib.sha256(blob).hexdigest() != a["sha256"]:
                    sys.exit(f"{a['url']}: the download does not match the catalog sha256")
                want = a["exe"]
                if a["archive"] == "zip":
                    with zipfile.ZipFile(io.BytesIO(blob)) as z:
                        data = z.read(want)
                else:
                    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as t:
                        names = {m.name.removeprefix("./"): m for m in t.getmembers() if m.isfile()}
                        if want not in names:
                            sys.exit(f"{a['url']}: no {want} in the archive")
                        fh = t.extractfile(names[want])
                        if fh is None:
                            sys.exit(f"{a['url']}: {want} is not a regular file in the archive")
                        data = fh.read()
                a["exe_sha256"] = hashlib.sha256(data).hexdigest()
                note = "" if old is None else (" (unchanged)" if old == a["exe_sha256"] else " (CHANGED from " + old[:16] + "...)")
                print(f"{name} {a['os']}/{a['arch']}: {want} sha256 {a['exe_sha256'][:16]}... ({len(data)} bytes){note}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    skip = "--skip-unreachable" in sys.argv
    for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
        cat = json.load(open(path, encoding="utf-8"))
        cks = cat.setdefault("checkpoints", {})
        by_files = {c["manifest_sha256"] + json.dumps(c["required"], sort_keys=True): k for k, c in cks.items()}
        for m in cat.get("models", []):
            dropped = []
            for r in list(m["recipes"]):
                if "checkpoint" in r:
                    continue
                try:
                    if "artifact" in r and "/" in r["artifact"] and not r["artifact"].startswith("hf:"):
                        ck = repo_recipe(r)
                    else:
                        sys.exit(f"{path}: recipe {r['id']} has nothing this script can pin")
                except Unreachable as e:
                    if not skip:
                        sys.exit(f"{m['name']}/{r['id']}: {e}")
                    print(f"SKIPPED {m['name']}/{r['id']}: {e}")
                    dropped.append(r)
                    continue
                if ck.pop("_needs_publisher", False):
                    # a repo without publisher.json borrows the one of another checkpoint (same publisher profile)
                    donor = [(c, f) for c in cks.values() for f in c["required"] if f["path"] == "publisher.json"]
                    if not donor:
                        sys.exit(f"{r['id']}: its repo has no publisher.json and no other checkpoint has one to borrow")
                    c, f = donor[0]
                    ck["extra"] = [dict(f, repo=c["repo"], revision=c["revision"])]
                key = ck["manifest_sha256"] + json.dumps(ck["required"], sort_keys=True)
                if key not in by_files:
                    by_files[key] = f"{m['name']}/{r['id']}"
                    cks[by_files[key]] = ck
                r["checkpoint"] = by_files[key]
                for k in ("artifact", "revision", "download_bytes", "draft_artifact"):
                    r.pop(k, None)
                print(f"{m['name']}/{r['id']}: {ck['files']} files, {ck['bytes'] / 2**30:.2f} GiB, "
                      f"{ck['repo']}@{ck['revision'][:12]}")
            m["recipes"] = [r for r in m["recipes"] if r not in dropped]
        add_package_sizes(cat)
        add_exe_hashes(cat)
        if not cks:
            del cat["checkpoints"]
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cat, f, indent=2)
            f.write("\n")
        print("wrote", path)


main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check every pin in a catalog against the real files. Read only: the catalog is not changed.

Usage: python EXTERNAL/scripts/verify_catalog.py tools/shim/catalogs/catalog.flare.json [--no-engines] [--no-checkpoints]

Engine packages (every OS and architecture): download the archive, compare its size and sha256 with the catalog,
read the engine program out of the archive in memory and compare its sha256 with exe_sha256.
Checkpoints: list the repo at the pinned commit with the Hugging Face tree API and compare the file count, the byte
total, manifest_sha256, and each required and extra file (size and sha256; a file that is not in LFS is downloaded
and hashed). A token is sent only when HF_TOKEN is set (to Hugging Face only); without one a private repo is
reported as a failure that names the cause (token missing, token without access, commit not found), not
skipped silently.
Needs network. Exit status 1 when anything differs or cannot be reached.
"""
import hashlib, io, json, os, re, sys, tarfile, urllib.error, urllib.parse, urllib.request, zipfile

HF = "https://huggingface.co"
SKIP = re.compile(r"(^|/)(\.gitattributes|[^/]*\.md)$")
bad = ok = 0


def headers(url):
    h = {"User-Agent": "verify_catalog"}
    if os.environ.get("HF_TOKEN") and url.startswith(HF):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    return h


def report(good, what, detail=""):
    global bad, ok
    if good:
        ok += 1
        print("OK  ", what)
    else:
        bad += 1
        print("FAIL", what, detail)


def fetch(url):
    req = urllib.request.Request(url, headers=headers(url))
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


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


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verify_engines(cat):
    for name, p in cat.get("packages", {}).items():
        sets = [v.get("artifacts", []) for v in p["versions"].values()] if "versions" in p else [p.get("artifacts", [])]
        for arts in sets:
            for a in arts:
                label = f"engine {name} {a['os']}/{a['arch']}"
                try:
                    blob = fetch(a["url"])
                except urllib.error.URLError as e:
                    report(False, label, f"download failed: {e}")
                    continue
                report(len(blob) == a.get("size", len(blob)), label + " size", f"{len(blob)} != {a.get('size')}")
                report(sha(blob) == a["sha256"], label + " archive sha256", sha(blob))
                want = a["exe"]
                try:
                    if a["archive"] == "zip":
                        data = zipfile.ZipFile(io.BytesIO(blob)).read(want)
                    else:
                        t = tarfile.open(fileobj=io.BytesIO(blob), mode="r:*")
                        m = {x.name.removeprefix("./"): x for x in t.getmembers() if x.isfile()}
                        fh = t.extractfile(m[want])
                        if fh is None:
                            raise KeyError(want)
                        data = fh.read()
                except KeyError:
                    report(False, label + f" holds {want}")
                    continue
                report(sha(data) == a.get("exe_sha256", "").lower(), label + f" {want} sha256", sha(data))


def tree(repo, rev):
    url = f"{HF}/api/models/{repo}/tree/{rev}?recursive=1"
    out = {}
    while url:
        req = urllib.request.Request(url, headers=headers(url))
        with urllib.request.urlopen(req, timeout=120) as r:
            for x in json.load(r):
                if x["type"] == "file":
                    out[x["path"]] = x
            link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def file_sha(repo, rev, x):
    if "lfs" in x:
        return x["lfs"]["oid"]
    return sha(fetch(f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(x['path'])}"))


def verify_checkpoints(cat):
    for cid, ck in cat.get("checkpoints", {}).items():
        label = f"checkpoint {cid}"
        repo, rev = ck["repo"], ck["revision"]
        try:
            files = tree(repo, rev)
        except urllib.error.HTTPError as e:
            report(False, label, f"{repo}@{rev[:12]}: HTTP {e.code}: {hf_reason(e.code)}")
            continue
        lines, count, total, by_path = [], 0, 0, {}
        for path, x in sorted(files.items()):
            if SKIP.search(path):
                continue
            h = file_sha(repo, rev, x)
            by_path[path] = (x["size"], h)
            lines.append(f"{path}\t{x['size']}\t{h}\n")
            count += 1
            total += x["size"]
        report(count == ck["files"], label + " file count", f"{count} != {ck['files']}")
        report(total == ck["bytes"], label + " bytes", f"{total} != {ck['bytes']}")
        report(sha("".join(lines).encode()) == ck["manifest_sha256"], label + " manifest_sha256")
        for f in ck.get("required", []):
            got = by_path.get(f["path"])
            report(got == (f["size"], f["sha256"]), label + f" required {f['path']}", got)
        for f in ck.get("extra", []):
            r2, v2 = f.get("repo", repo), f.get("revision", rev)
            try:
                x = tree(r2, v2).get(f.get("source_path", f["path"]))
            except urllib.error.HTTPError as e:
                report(False, label + f" extra {f['path']}", f"{r2}@{v2[:12]}: HTTP {e.code}: {hf_reason(e.code)}")
                continue
            got = (x["size"], file_sha(r2, v2, x)) if x else None
            report(got == (f["size"], f["sha256"]), label + f" extra {f['path']} ({r2}@{v2[:12]})", got)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    cat = json.load(open(args[0], encoding="utf-8"))
    if "--no-engines" not in sys.argv:
        verify_engines(cat)
    if "--no-checkpoints" not in sys.argv:
        verify_checkpoints(cat)
    print(f"\n{ok} ok, {bad} failed")
    sys.exit(1 if bad else 0)


main()

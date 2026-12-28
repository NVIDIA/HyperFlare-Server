// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#include "server-catalog.h"

#include "build-info.h"
#include "common.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#if defined(_WIN32)
#   define WIN32_LEAN_AND_MEAN
#   define NOMINMAX
#   include <windows.h>
#endif

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

static server_catalog_error cat_err(int status, const std::string & type, const std::string & msg) {
    return server_catalog_error{status, type, msg, {}};
}

[[maybe_unused]] static std::string lowercase(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

static bool is_hex(const std::string & s, size_t n) {
    return s.size() == n && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

// numeric parts of a version or build tag ("0.7.4", "b11901"), compared part by part
static std::vector<long> version_parts(const std::string & v) {
    std::vector<long> parts;
    std::string cur;
    for (char c : v + " ") {
        if (std::isdigit((unsigned char) c)) {
            cur += c;
        } else if (!cur.empty()) {
            parts.push_back(std::stol(cur.substr(0, 9)));
            cur.clear();
        }
    }
    return parts;
}

static int version_cmp(const std::string & a, const std::string & b) {
    const auto pa = version_parts(a), pb = version_parts(b);
    for (size_t i = 0; i < std::max(pa.size(), pb.size()); i++) {
        const long x = i < pa.size() ? pa[i] : 0, y = i < pb.size() ? pb[i] : 0;
        if (x != y) {
            return x < y ? -1 : 1;
        }
    }
    return 0;
}

static std::string self_exe() {
#if defined(_WIN32)
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
    return n ? fs::path(std::wstring(buf, n)).string() : "llama-server";
#else
    std::error_code ec;
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? "llama-server" : p.string();
#endif
}

// quote words that hold spaces so server_engine_split_cmd() gives them back; no escapes exist
static std::string join_cmd(const std::vector<std::string> & argv) {
    std::string out;
    for (const auto & w : argv) {
        if (w.find('"') != std::string::npos) {
            throw cat_err(400, "invalid_request_error", "a command argument contains a double quote: " + w);
        }
        if (!out.empty()) {
            out += ' ';
        }
        out += (w.empty() || w.find_first_of(" \t") != std::string::npos) ? "\"" + w + "\"" : w;
    }
    return out;
}

using vars_t = std::map<std::string, std::string>;

// replace {key} in one word; keys not in vars are kept ({port} and {host} are the router's)
static std::string render_word(std::string s, const vars_t & vars) {
    for (const auto & [k, v] : vars) {
        const std::string key = "{" + k + "}";
        for (size_t pos = s.find(key); pos != std::string::npos; pos = s.find(key, pos + v.size())) {
            s.replace(pos, key.size(), v);
        }
    }
    return s;
}

static std::vector<std::string> render_words(const json & words, const vars_t & vars) {
    std::vector<std::string> out;
    if (!words.is_array()) {
        return out;
    }
    for (const auto & w : words) {
        out.push_back(render_word(w.get<std::string>(), vars));
    }
    return out;
}

// --- per-load limits (context length, concurrency) ---------------------------------------------
// An engine says how to set a limit with a word list that has {value}: "ctx_args" for the context
// length (n_ctx) and "concurrency_args" for the number of requests served at once (max_concurrency).
// A recipe keeps its own value in "args"; a request replaces it. "limits": {"n_ctx": {"max": N}, ...}
// in a recipe caps what a client may ask for.
struct limit_kind { const char * field; const char * engine_key; };
static const limit_kind LIMIT_KINDS[] = { {"n_ctx", "ctx_args"}, {"max_concurrency", "concurrency_args"} };

// the flag a template starts with, e.g. --ctx-size
static std::string template_flag(const json & tmpl) {
    if (tmpl.is_array() && !tmpl.empty() && tmpl[0].is_string()) {
        const std::string f = tmpl[0].get<std::string>();
        if (!f.empty() && f[0] == '-') return f;
    }
    return "";
}

// the value the recipe's own args give to a flag, or 0
static int64_t args_value(const json & args, const std::string & flag) {
    if (flag.empty() || !args.is_array()) return 0;
    for (size_t i = 0; i + 1 < args.size(); i++) {
        if (args[i].is_string() && args[i].get<std::string>() == flag && args[i + 1].is_string()) {
            try { return std::stoll(args[i + 1].get<std::string>()); } catch (...) { return 0; }
        }
    }
    return 0;
}

// what a client may set for a recipe: {"n_ctx": {"supported": true, "default": N, "max": N}, ...}
static json limits_view(const json & eng, const json & r) {
    json out = json::object();
    for (const auto & k : LIMIT_KINDS) {
        json v = {{"supported", eng.contains(k.engine_key)}};
        if (eng.contains(k.engine_key)) {
            const int64_t def = args_value(r.value("args", json::array()), template_flag(eng[k.engine_key]));
            if (def > 0) v["default"] = def;
            if (r.contains("limits") && r["limits"].contains(k.field) && r["limits"][k.field].contains("max")) {
                v["max"] = r["limits"][k.field]["max"];
            }
        }
        out[k.field] = v;
    }
    return out;
}

// the recipe's args with the client's limits applied: the recipe's own flag is dropped and the
// engine's template is appended with the value
static std::vector<std::string> apply_limits(const json & eng, const json & r, const std::string & eng_name,
                                             int64_t n_ctx, int64_t max_concurrency) {
    std::vector<std::string> args;
    for (const auto & a : r.value("args", json::array())) args.push_back(a.get<std::string>());
    const int64_t asked[] = {n_ctx, max_concurrency};
    for (size_t i = 0; i < 2; i++) {
        if (asked[i] <= 0) continue;
        const auto & k = LIMIT_KINDS[i];
        if (!eng.contains(k.engine_key)) {
            throw cat_err(400, "unsupported_parameter", std::string("engine ") + eng_name + " cannot set " + k.field + ": it has no " + k.engine_key);
        }
        if (r.contains("limits") && r["limits"].contains(k.field) && r["limits"][k.field].contains("max")) {
            const int64_t mx = r["limits"][k.field]["max"].get<int64_t>();
            if (asked[i] > mx) {
                throw cat_err(400, "invalid_request_error", std::string(k.field) + " " + std::to_string(asked[i]) + " is above the maximum " +
                              std::to_string(mx) + " of recipe " + r.value("id", ""));
            }
        }
        const std::string flag = template_flag(eng[k.engine_key]);
        for (size_t j = 0; !flag.empty() && j < args.size();) {
            if (args[j] == flag) {
                args.erase(args.begin() + j);
                if (j < args.size() && (args[j].empty() || args[j][0] != '-')) args.erase(args.begin() + j);
            } else {
                j++;
            }
        }
        auto more = render_words(eng[k.engine_key], {{"value", std::to_string(asked[i])}});
        args.insert(args.end(), more.begin(), more.end());
    }
    return args;
}

// the engine's {gpus}: indices the hardware probe picked for this recipe, "0" when it found none
static std::string gpus_var(const json & recipe, const json & platforms, const server_hw_info & h) {
    const auto sel = server_hw_select_gpus(recipe.value("requires", json::object()), platforms, h);
    std::string out;
    for (size_t i : sel) out += (out.empty() ? "" : ",") + std::to_string(i);
    return out.empty() ? "0" : out;
}

// --- paths the caller gives -------------------------------------------------------------------

static std::string cmp_key(const fs::path & p) {
#if defined(_WIN32)
    return lowercase(p.generic_string());
#else
    return p.generic_string();
#endif
}

// true when child is root or below it, compared component by component
static bool path_inside(const fs::path & child, const fs::path & root) {
    auto c = child.begin();
    for (auto r = root.begin(); r != root.end(); ++r, ++c) {
        if (c == child.end() || cmp_key(*c) != cmp_key(*r)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------

struct server_catalog::impl {
    json data = {{"platforms", json::object()}, {"hardware", json::array()}, {"packages", json::object()},
                 {"engines", json::object()}, {"checkpoints", json::object()}, {"models", json::array()}};
    fs::path    root;
    std::vector<fs::path> allowed_roots; // empty: any path the caller gives is accepted
    std::mutex  mtx;
    server_hw_info hw;
    bool        hw_ready = false;
    std::vector<std::string> hw_ids;

    const server_hw_info & host(int64_t vram_override = 0, server_hw_info * scratch = nullptr) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!hw_ready) {
            hw = server_hw_probe();
            hw_ids = server_hw_resolve_ids(data["hardware"], data["platforms"], hw);
            hw_ready = true;
        }
        if (vram_override > 0 && scratch) {
            *scratch = hw;
            for (auto & g : scratch->gpus) {
                g.vram_total = (uint64_t) vram_override * 1024 * 1024;
                g.integrated = false; // an explicit figure is used as given, not capped by host RAM
            }
            return *scratch;
        }
        return hw;
    }

    fs::path state_dir() const { return root / "state"; }

    // versions of a package: tag -> artifacts[]
    std::vector<std::pair<std::string, json>> versions(const std::string & name) const {
        std::vector<std::pair<std::string, json>> out;
        const json & p = data["packages"].at(name);
        if (p.contains("versions")) {
            for (auto it = p["versions"].begin(); it != p["versions"].end(); ++it) {
                out.emplace_back(it.key(), it.value().value("artifacts", json::array()));
            }
        } else if (p.contains("version")) {
            out.emplace_back(p["version"].get<std::string>(), p.value("artifacts", json::array()));
        }
        return out;
    }

    // the files of one artifact, with urls derived from the package source when not given
    json artifact_files(const std::string & name, const std::string & ver, const json & art) const {
        json files = json::array();
        const json & pkg = data["packages"].at(name);
        auto derive = [&](const json & f) {
            json x = f;
            if (!x.contains("url") && pkg.contains("source") && pkg["source"].value("type", "") == "github-release") {
                auto sub = [&](std::string s) {
                    for (size_t p = s.find("{version}"); p != std::string::npos; p = s.find("{version}")) s.replace(p, 9, ver);
                    return s;
                };
                x["url"] = "https://github.com/" + pkg["source"].value("repo", "") + "/releases/download/" +
                           sub(pkg["source"].value("tag", "")) + "/" + sub(x.value("asset", x.value("name", "")));
            }
            if (!x.contains("archive")) {
                x["archive"] = art.value("archive", "");
            }
            if (!x.contains("name")) {
                const std::string u = x.value("url", "");
                x["name"] = u.substr(u.find_last_of('/') + 1);
            }
            return x;
        };
        if (art.contains("files")) {
            for (const auto & f : art["files"]) files.push_back(derive(f));
        } else {
            json f = {{"url", art.value("url", "")}, {"sha256", art.value("sha256", "")}};
            if (art.contains("asset")) f["asset"] = art["asset"];
            if (art.contains("size"))  f["size"]  = art["size"];
            if (f["url"].get<std::string>().empty()) f.erase("url");
            files.push_back(derive(f));
        }
        return files;
    }

    // the artifact of this host, a null json when none fits
    json select_artifact(const std::string & name, const std::string & ver, const server_hw_info & h, std::string & reason) {
        for (const auto & [v, arts] : versions(name)) {
            if (v != ver) continue;
            for (const auto & a : arts) {
                if (a.value("os", h.os) != h.os || a.value("arch", h.arch) != h.arch) continue;
                std::string why;
                if (a.contains("requires") && !server_hw_match(a["requires"], data["platforms"], hw_ids, h, why)) {
                    reason = why;
                    continue;
                }
                return a;
            }
        }
        if (reason.empty()) reason = "no artifact for " + h.os + "/" + h.arch;
        return json();
    }

    // version to use for a recipe: the pin, else the highest catalog version at or above the minimum
    std::string pick_version(const std::string & pkg, const json & recipe) const {
        const std::string pin = recipe.value("package_version", "");
        const std::string min = recipe.value("package_min_version", "");
        if (!pin.empty()) return pin;
        std::string best;
        for (const auto & [v, arts] : versions(pkg)) {
            if (!min.empty() && version_cmp(v, min) < 0) continue;
            if (best.empty() || version_cmp(v, best) > 0) best = v;
        }
        return best;
    }

    const json * find_model(const std::string & name) const {
        for (const auto & m : data["models"]) if (m.value("name", "") == name) return &m;
        return nullptr;
    }

    // why a recipe cannot run on this host, empty when it can
    std::string incompatible(const json & recipe, const server_hw_info & h) {
        std::string why;
        if (recipe.contains("requires") && !server_hw_match(recipe["requires"], data["platforms"], hw_ids, h, why)) {
            return why;
        }
        const std::string eng = recipe.value("engine", "");
        if (!data["engines"].contains(eng)) return "unknown engine " + eng;
        if (data["engines"][eng].value("builtin", false)) {
            const std::string min = recipe.value("package_min_version", "");
            // a build from a source tree without git history reports build 0: its age is unknown, so the
            // minimum cannot be checked and is not enforced (otherwise every builtin recipe would be refused)
            if (!min.empty() && llama_build_number() > 0 && version_cmp(llama_build_info(), min) < 0) {
                return "needs llama.cpp " + min + " or newer, this server is " + std::string(llama_build_info());
            }
            return "";
        }
        if (data["engines"][eng].contains("package")) {
            const std::string pkg = data["engines"][eng]["package"];
            const std::string ver = pick_version(pkg, recipe);
            if (ver.empty()) return "no package version of " + pkg + " satisfies the recipe";
            std::string reason;
            if (select_artifact(pkg, ver, h, reason).is_null()) return "package " + pkg + " " + ver + ": " + reason;
        }
        return "";
    }

    // a checkpoint is the whole repo at one commit. "files" and "bytes" count that repo, "manifest_sha256" pins its file
    // list, "required" are the repo files the server checks before a load, and "extra" are files of other repos the
    // caller adds to the folder. This gives the required and the extra files with the urls a client fetches them from
    json checkpoint_files(const json & ck, const char * key) const {
        json files = json::array();
        for (const auto & f : ck.value(key, json::array())) {
            const std::string repo = f.value("repo", ck.value("repo", ""));
            const std::string rev  = f.value("revision", ck.value("revision", ""));
            const std::string src  = f.value("source_path", f.value("path", ""));
            json x = {{"path", f.value("path", "")},
                      {"url", f.contains("url") ? f["url"].get<std::string>() : "https://huggingface.co/" + repo + "/resolve/" + rev + "/" + src},
                      {"size", f.value("size", (int64_t) 0)}, {"sha256", f.value("sha256", "")}};
            files.push_back(std::move(x));
        }
        return files;
    }

    // what the caller has to download for a recipe: the engine package of this host and the checkpoint.
    // full = false gives only the totals
    json assets_view(const json & r, const server_hw_info & h, bool full) {
        json engine = nullptr, checkpoint = nullptr;
        int64_t files = 0, bytes = 0;
        const std::string eng = r.value("engine", "");
        if (data["engines"].contains(eng) && !data["engines"][eng].value("builtin", false) && data["engines"][eng].contains("package")) {
            const std::string pkg = data["engines"][eng]["package"];
            const std::string ver = pick_version(pkg, r);
            std::string reason;
            const json art = ver.empty() ? json() : select_artifact(pkg, ver, h, reason);
            if (!art.is_null()) {
                json fl = json::array();
                for (const auto & f : artifact_files(pkg, ver, art)) {
                    json x = {{"path", f.value("name", "")}, {"url", f.value("url", "")}, {"sha256", f.value("sha256", "")}};
                    if (f.contains("size")) {
                        x["size"] = f["size"];
                        bytes += f["size"].get<int64_t>();
                    }
                    files++;
                    fl.push_back(std::move(x));
                }
                json expand = {{"archive", art.value("archive", "")}, {"exe", art.value("exe", "")}, {"exe_sha256", art.value("exe_sha256", "")}};
                if (art.contains("files") && !art["files"].empty() && art["files"][0].contains("strip")) {
                    expand["strip"] = art["files"][0]["strip"];
                }
                engine = {{"id", "engine:" + pkg + "@" + ver}, {"package", pkg}, {"version", ver}, {"files", fl}, {"expand", expand}};
            }
        }
        const std::string ck_id = r.value("checkpoint", "");
        if (!ck_id.empty() && data["checkpoints"].contains(ck_id)) {
            const json & ck = data["checkpoints"][ck_id];
            const json extra = checkpoint_files(ck, "extra");
            files += ck.value("files", (int64_t) 0) + (int64_t) extra.size();
            bytes += ck.value("bytes", (int64_t) 0);
            for (const auto & f : extra) bytes += f["size"].get<int64_t>();
            checkpoint = {{"id", "checkpoint:" + ck_id}, {"repo", ck.value("repo", "")}, {"revision", ck.value("revision", "")},
                          {"files", ck.value("files", (int64_t) 0)}, {"bytes", ck.value("bytes", (int64_t) 0)},
                          {"manifest_sha256", ck.value("manifest_sha256", "")}, {"required", checkpoint_files(ck, "required")}, {"extra", extra}};
        }
        json v = {{"files", files}, {"bytes", bytes}};
        if (full) {
            v["engine"]     = engine;
            v["checkpoint"] = checkpoint;
        }
        return v;
    }

    json recipe_view(const json & r, const server_hw_info & h, bool full_assets) {
        json v = {{"id", r.value("id", "")}, {"engine", r.value("engine", "")}};
        for (const char * k : {"precision", "status", "variant", "est_vram_mb", "notes"}) {
            if (r.contains(k)) v[k] = r[k];
        }
        const std::string why = incompatible(r, h);
        v["compatible"] = why.empty();
        if (!why.empty()) v["reason"] = why;
        const std::string eng = r.value("engine", "");
        if (data["engines"].contains(eng)) {
            const json & e = data["engines"][eng];
            if (e.value("builtin", false)) {
                v["engine_status"] = "builtin";
            } else if (e.contains("package")) {
                v["package"]         = e["package"];
                v["package_version"] = pick_version(e["package"], r);
            }
            v["limits"] = limits_view(e, r);
        }
        v["assets"] = assets_view(r, h, full_assets);
        return v;
    }

    // a directory the caller names: absolute, no "..", it exists, and below an allowed root when roots are set.
    // The returned path has symbolic links resolved
    fs::path check_dir(const std::string & given, const char * what) const {
        if (given.empty()) {
            throw cat_err(400, "invalid_request_error", std::string(what) + " must be a non-empty string");
        }
        const fs::path p = fs::u8path(given);
        if (!p.is_absolute()) {
            throw cat_err(400, "invalid_request_error", std::string(what) + " must be an absolute path");
        }
        for (const auto & part : p) {
            if (part == "..") {
                throw cat_err(400, "path_not_allowed", std::string(what) + " must not contain \"..\"");
            }
        }
        std::error_code ec;
        if (!fs::is_directory(p, ec)) {
            throw cat_err(400, "path_not_found", std::string(what) + " is not a directory: " + given);
        }
        const fs::path real = fs::canonical(p, ec);
        if (ec) {
            throw cat_err(400, "path_not_found", std::string(what) + " cannot be resolved: " + given);
        }
        if (!allowed_roots.empty() &&
            std::none_of(allowed_roots.begin(), allowed_roots.end(), [&](const fs::path & r) { return path_inside(real, r); })) {
            throw cat_err(400, "path_not_allowed", std::string(what) + " is not under an allowed root: " + given);
        }
        return real;
    }
};

// ---------------------------------------------------------------------------------------------

// sha256 of a file, as 64 lower case hex characters; empty when the file cannot be read. Used for the engine program only
// (the checkpoint files are the caller's to verify)
static std::string sha256_file(const fs::path & path) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    auto block = [&](const unsigned char * p) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };
    std::vector<unsigned char> buf(1 << 20);
    unsigned char tail[128];
    uint64_t total = 0;
    size_t have = 0; // bytes of buf not yet compressed
    for (;;) {
        in.read((char *) buf.data() + have, (std::streamsize) (buf.size() - have));
        const size_t got = (size_t) in.gcount();
        if (got == 0 && in.bad()) return "";
        total += got;
        have += got;
        size_t off = 0;
        for (; off + 64 <= have; off += 64) block(buf.data() + off);
        have -= off;
        if (have > 0 && off > 0) memmove(buf.data(), buf.data() + off, have);
        if (!in) break; // the last (short) read
    }
    // padding: 0x80, zeros, the length in bits
    memcpy(tail, buf.data(), have);
    tail[have] = 0x80;
    const size_t pad = have < 56 ? 64 : 128;
    memset(tail + have + 1, 0, pad - have - 1);
    for (int i = 0; i < 8; i++) tail[pad - 1 - i] = (unsigned char) ((total * 8) >> (8 * i));
    for (size_t off = 0; off < pad; off += 64) block(tail + off);
    static const char * hex = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 8; i++) {
        for (int s = 28; s >= 0; s -= 4) out += hex[(h[i] >> s) & 0xf];
    }
    return out;
}

static bool safe_relative(const std::string & s) {
    if (s.empty() || s[0] == '/' || s[0] == '\\' || s.find(':') != std::string::npos || s.find('\\') != std::string::npos) {
        return false;
    }
    const fs::path p = fs::u8path(s);
    return p.is_relative() && std::none_of(p.begin(), p.end(), [](const fs::path & c) { return c == ".."; });
}

static void check_sha(const std::string & s, const std::string & where) {
    if (!is_hex(s, 64)) {
        throw std::runtime_error(where + ": sha256 is missing or not 64 hex characters");
    }
}

static void merge_file(json & data, const json & in, const std::string & path) {
    if (in.value("schema", 0) != 1) {
        throw std::runtime_error(path + ": unsupported catalog schema");
    }
    for (const char * key : {"platforms", "packages", "engines", "checkpoints"}) {
        if (in.contains(key)) {
            for (auto it = in[key].begin(); it != in[key].end(); ++it) data[key][it.key()] = it.value();
        }
    }
    for (const auto & h : in.value("hardware", json::array())) {
        auto & arr = data["hardware"];
        auto at = std::find_if(arr.begin(), arr.end(), [&](const json & x) { return x.value("id", "") == h.value("id", ""); });
        if (at != arr.end()) *at = h; else arr.push_back(h);
    }
    for (const auto & m : in.value("models", json::array())) {
        auto & arr = data["models"];
        auto at = std::find_if(arr.begin(), arr.end(), [&](const json & x) { return x.value("name", "") == m.value("name", ""); });
        if (at == arr.end()) {
            arr.push_back(m);
            continue;
        }
        // same model in two catalogs: the first file keeps its model fields, a later file only adds missing ones (the same rule for every catalog file)
        for (auto it = m.begin(); it != m.end(); ++it) {
            if (it.key() != "recipes" && !at->contains(it.key())) (*at)[it.key()] = it.value();
        }
        for (const auto & r : m.value("recipes", json::array())) { // recipes join
            auto & rs = (*at)["recipes"];
            auto same = std::find_if(rs.begin(), rs.end(), [&](const json & x) { return x.value("id", "") == r.value("id", ""); });
            if (same != rs.end()) *same = r; else rs.push_back(r);
        }
    }
}

static void validate_url(const std::string & u, const std::string & where) {
    if (u.rfind("https://", 0) != 0) {
        throw std::runtime_error(where + ": url must be https: " + u);
    }
}

static void validate(const json & data) {
    for (auto pit = data["packages"].begin(); pit != data["packages"].end(); ++pit) {
        const json & p = pit.value();
        std::vector<std::pair<std::string, json>> sets;
        if (p.contains("versions")) {
            for (auto v = p["versions"].begin(); v != p["versions"].end(); ++v) sets.emplace_back(v.key(), v.value().value("artifacts", json::array()));
        } else {
            sets.emplace_back(p.value("version", ""), p.value("artifacts", json::array()));
        }
        for (const auto & [ver, arts] : sets) {
            for (const auto & a : arts) {
                const std::string where = "package " + pit.key() + " " + ver;
                if (!a.contains("exe") || !safe_relative(a.value("exe", ""))) throw std::runtime_error(where + ": artifact exe is missing or not a relative path");
                // the server hashes the engine program before it starts it, so every artifact has to pin it
                check_sha(a.value("exe_sha256", ""), where + " exe_sha256");
                if (a.contains("files")) {
                    for (const auto & f : a["files"]) {
                        check_sha(f.value("sha256", ""), where);
                        validate_url(f.value("url", ""), where);
                    }
                } else {
                    check_sha(a.value("sha256", ""), where);
                    const std::string u = a.value("url", "");
                    if (!u.empty()) validate_url(u, where);
                    if (u.empty() && !p.contains("source")) throw std::runtime_error(where + ": artifact has no url and the package no source");
                }
            }
        }
    }
    for (auto e = data["engines"].begin(); e != data["engines"].end(); ++e) {
        if (!e.value().value("builtin", false) && !e.value().contains("cmd")) throw std::runtime_error("engine " + e.key() + ": no cmd");
        if (e.value().contains("package") && !data["packages"].contains(e.value()["package"].get<std::string>())) {
            throw std::runtime_error("engine " + e.key() + ": unknown package " + e.value()["package"].get<std::string>());
        }
    }
    // every checkpoint is pinned to a commit and every file to a sha256, so what a client fetches is frozen
    for (auto it = data["checkpoints"].begin(); it != data["checkpoints"].end(); ++it) {
        const json & ck = it.value();
        const std::string where = "checkpoint " + it.key();
        if (ck.contains("revision") && !is_hex(ck["revision"].get<std::string>(), 40)) {
            throw std::runtime_error(where + ": revision must be a 40 character commit id, not a branch or tag");
        }
        for (const char * k : {"files", "bytes"}) {
            if (!ck.contains(k) || !ck[k].is_number_integer() || ck[k].get<int64_t>() < 0) {
                throw std::runtime_error(where + ": \"" + k + "\" must be an integer of 0 or more (the totals of the repo at this commit)");
            }
        }
        check_sha(ck.value("manifest_sha256", ""), where + " manifest_sha256");
        if (!ck.contains("required") || !ck["required"].is_array() || ck["required"].empty()) {
            throw std::runtime_error(where + ": no required files");
        }
        for (const char * list : {"required", "extra"}) {
            if (!ck.contains(list)) continue;
            if (!ck[list].is_array()) throw std::runtime_error(where + ": " + list + " must be a list");
            for (const auto & f : ck[list]) {
                const std::string fw = where + " " + list + " file " + f.value("path", "");
                if (!safe_relative(f.value("path", ""))) throw std::runtime_error(fw + ": path must be relative, without \"..\"");
                check_sha(f.value("sha256", ""), fw);
                if (!f.contains("size") || !f["size"].is_number_integer() || f["size"].get<int64_t>() < 0) throw std::runtime_error(fw + ": size must be an integer of 0 or more");
                if (f.contains("url")) {
                    validate_url(f["url"].get<std::string>(), fw);
                } else {
                    const std::string rev = f.value("revision", ck.value("revision", ""));
                    if (!is_hex(rev, 40)) throw std::runtime_error(fw + ": no 40 character commit id (revision)");
                    if (f.value("repo", ck.value("repo", "")).empty()) throw std::runtime_error(fw + ": no repo");
                }
            }
        }
    }
    for (const auto & m : data["models"]) {
        for (const auto & r : m.value("recipes", json::array())) {
            const std::string where = "model " + m.value("name", "") + " recipe " + r.value("id", "");
            if (!data["engines"].contains(r.value("engine", ""))) {
                throw std::runtime_error(where + ": unknown engine " + r.value("engine", ""));
            }
            if (!r.contains("checkpoint") || !data["checkpoints"].contains(r.value("checkpoint", ""))) {
                throw std::runtime_error(where + ": checkpoint " + r.value("checkpoint", "(none)") + " is not in the catalog");
            }
            // "entry" is the file the engine is started on (the {entry} placeholder); it has to be one of the checkpoint files
            if (r.contains("entry")) {
                const std::string entry = r["entry"].is_string() ? r["entry"].get<std::string>() : "";
                bool found = false;
                const json & cks = data["checkpoints"][r["checkpoint"].get<std::string>()];
                for (const char * list : {"required", "extra"}) {
                    for (const auto & f : cks.value(list, json::array())) found = found || f.value("path", "") == entry;
                }
                if (!found) {
                    throw std::runtime_error(where + ": entry " + entry + " is not a file of checkpoint " + r["checkpoint"].get<std::string>());
                }
            }
        }
    }
}

server_catalog::server_catalog(const common_params & params) : d(std::make_shared<impl>()), paths(params.models_catalog) {
    const char * env = std::getenv("LLAMA_ENGINES_DIR");
    d->root = env && *env ? fs::u8path(env) : fs::path(fs_get_cache_directory()) / "engines";
    for (const auto & r : params.allowed_roots) {
        std::error_code ec;
        const fs::path p = fs::weakly_canonical(fs::u8path(r), ec);
        if (ec || !fs::u8path(r).is_absolute()) {
            throw std::runtime_error("--allowed-root must be an absolute path: " + r);
        }
        d->allowed_roots.push_back(p);
    }
    for (const auto & p : paths) {
        std::ifstream f(fs::u8path(p));
        if (!f) {
            throw std::runtime_error("cannot open catalog " + p);
        }
        json in;
        try {
            in = json::parse(f);
        } catch (const std::exception & e) {
            throw std::runtime_error("catalog " + p + " is not valid JSON: " + e.what());
        }
        merge_file(d->data, in, p);
    }
    if (!paths.empty()) {
        validate(d->data);
        LOG_INF("catalog: %zu file(s), %zu models, %zu engines, %zu packages, %zu checkpoints\n", paths.size(), d->data["models"].size(),
                d->data["engines"].size(), d->data["packages"].size(), d->data["checkpoints"].size());
    }
}

bool server_catalog::has_model(const std::string & name) const {
    return d->find_model(name) != nullptr;
}

// ---------------------------------------------------------------------------------------------
// view

json server_catalog::catalog_view(bool all, int64_t vram_mb_override, const std::string & only_model,
                                  const std::string & only_recipe, bool full_assets) {
    server_hw_info scratch;
    const server_hw_info & h = d->host(vram_mb_override, &scratch);
    if (!only_model.empty() && !d->find_model(only_model)) {
        throw cat_err(404, "not_found_error", "model '" + only_model + "' is not in the catalog");
    }
    if (!only_recipe.empty() && only_model.empty()) {
        throw cat_err(400, "invalid_request_error", "recipe needs model");
    }
    json models = json::array();
    for (const auto & m : d->data["models"]) {
        if (!only_model.empty() && m.value("name", "") != only_model) continue;
        json recipes = json::array();
        std::string best;
        std::set<std::string> listed; // engines that already have a compatible recipe in this list
        for (const auto & r : m.value("recipes", json::array())) {
            if (!only_recipe.empty() && r.value("id", "") != only_recipe) continue;
            json v = d->recipe_view(r, h, full_assets);
            const bool ok = v["compatible"].get<bool>();
            if (ok && best.empty()) best = v["id"];
            // Without ?all=1 each engine shows only its best compatible recipe: lower memory tiers of the
            // same engine would never be chosen on this host. A load can still pin one by id.
            if (ok && !all && only_recipe.empty() && !listed.insert(v["engine"].get<std::string>()).second) continue;
            if (all || ok || !only_recipe.empty()) recipes.push_back(std::move(v));
        }
        if (recipes.empty()) {
            if (!only_recipe.empty()) throw cat_err(404, "not_found_error", "model '" + only_model + "' has no recipe '" + only_recipe + "'");
            continue;
        }
        json mv = {{"name", m.value("name", "")}};
        for (const char * k : {"display_name", "modalities", "source_url", "summary"}) if (m.contains(k)) mv[k] = m[k];
        mv["default_recipe"] = best.empty() ? json(nullptr) : json(best);
        mv["recipes"] = std::move(recipes);
        models.push_back(std::move(mv));
    }
    return {{"object", "list"}, {"host", server_hw_to_json(h)}, {"sources", paths}, {"data", models}};
}

// ---------------------------------------------------------------------------------------------
// recipes

static std::pair<const json *, json> pick_recipe(server_catalog::impl & d, const std::string & model, const std::string & recipe_id,
                                                 const std::string & engine, const server_hw_info & h) {
    const json * m = d.find_model(model);
    if (!m) throw cat_err(404, "not_found_error", "model '" + model + "' is not in the catalog");
    std::string first_reason;
    for (const auto & r : m->value("recipes", json::array())) {
        if (!recipe_id.empty() && r.value("id", "") != recipe_id) continue;
        if (!engine.empty() && r.value("engine", "") != engine) continue;
        const std::string why = d.incompatible(r, h);
        if (why.empty()) return {m, r};
        if (first_reason.empty()) first_reason = r.value("id", "") + ": " + why;
        if (!recipe_id.empty()) throw cat_err(400, "recipe_not_compatible", "recipe " + recipe_id + " cannot run on this host: " + why);
    }
    if (!recipe_id.empty()) throw cat_err(404, "not_found_error", "model '" + model + "' has no recipe '" + recipe_id + "'");
    throw cat_err(400, "recipe_not_compatible", "no recipe of '" + model + "'" + (engine.empty() ? "" : " for engine " + engine) +
                  " can run on this host" + (first_reason.empty() ? "" : " (" + first_reason + ")"));
}

server_catalog::launch server_catalog::prepare_load(const std::string & model, const std::string & recipe_id,
                                                     const std::string & engine,
                                                     int64_t n_ctx, int64_t max_concurrency,
                                                     const std::string & engine_dir, const std::string & model_path) {
    const server_hw_info & h = d->host();
    const json r = pick_recipe(*d, model, recipe_id, engine, h).second;
    const std::string eng_name = r.value("engine", "");
    const json & eng = d->data["engines"][eng_name];
    // validate the client's limits first: a bad request must start nothing
    const std::vector<std::string> recipe_args = apply_limits(eng, r, eng_name, n_ctx, max_concurrency);
    const bool builtin = eng.value("builtin", false);
    const std::string ck_id = r.value("checkpoint", "");
    const json & ck = d->data["checkpoints"].at(ck_id);

    // the engine's program, inside the folder the caller expanded it into
    fs::path exe;
    std::string version;
    fs::path engine_real;
    if (!builtin) {
        if (engine_dir.empty()) {
            throw cat_err(400, "invalid_request_error", "engine " + eng_name + " needs engine_dir, the folder its package was expanded into");
        }
        engine_real = d->check_dir(engine_dir, "engine_dir");
        const std::string pkg = eng.value("package", "");
        std::string reason;
        version = d->pick_version(pkg, r);
        const json art = d->select_artifact(pkg, version, h, reason);
        if (art.is_null()) {
            throw cat_err(400, "recipe_not_compatible", "package " + pkg + " " + version + ": " + reason);
        }
        exe = engine_real / fs::u8path(art.value("exe", ""));
        std::error_code ec;
        if (!fs::is_regular_file(exe, ec)) {
            throw cat_err(400, "exe_not_found", "engine_dir has no " + art.value("exe", "") + ": expand the package of engine " + eng_name + " into it");
        }
        const fs::path exe_real = fs::canonical(exe, ec);
        if (ec || !path_inside(exe_real, engine_real)) {
            throw cat_err(400, "path_not_allowed", "the engine program " + art.value("exe", "") + " resolves outside engine_dir");
        }
        exe = exe_real;
        // the program must be the one the catalog pins (a fake program in a folder the caller picked is not started)
        std::string want = art.value("exe_sha256", "");
        std::transform(want.begin(), want.end(), want.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        const std::string got = sha256_file(exe_real);
        if (got.empty()) {
            // not a mismatch: the file is locked or unreadable (an antivirus scan can hold it for a moment), so retry
            throw cat_err(409, "engine_unreadable", "the engine program " + art.value("exe", "") + " in engine_dir cannot be read to check it");
        }
        if (got != want) {
            throw cat_err(409, "engine_hash_mismatch", "the engine program " + art.value("exe", "") + " in engine_dir is not the one the catalog pins for " + pkg + " " +
                          version + " (sha256 " + got.substr(0, 16) + "..., expected " + want.substr(0, 16) + "...): expand the package archive into engine_dir again");
        }
    }

    // the checkpoint files: they must all be there with the catalog's size (a stat, nothing is read)
    if (model_path.empty()) {
        throw cat_err(400, "invalid_request_error", "model " + model + " needs model_path, the folder its checkpoint files were downloaded into");
    }
    const fs::path model_real = d->check_dir(model_path, "model_path");
    {
        std::string missing;
        size_t n_missing = 0;
        for (const char * list : {"required", "extra"}) {
            for (const auto & f : ck.value(list, json::array())) {
                std::error_code ec;
                const fs::path p = model_real / fs::u8path(f.value("path", ""));
                const bool ok = fs::is_regular_file(p, ec) && (int64_t) fs::file_size(p, ec) == f["size"].get<int64_t>();
                if (!ok && n_missing++ < 10) missing += (missing.empty() ? "" : ", ") + f.value("path", "");
            }
        }
        if (n_missing > 0) {
            server_catalog_error e = cat_err(409, "assets_incomplete", std::to_string(n_missing) + " checkpoint file(s) are missing or have the wrong size in model_path, first: " + missing);
            e.extra = {{"missing", missing}};
            throw e;
        }
    }

    launch out;
    out.name       = model;
    out.recipe_id  = r.value("id", "");
    out.artifact   = r.value("artifact", ck.value("repo", ""));
    out.ready_path = eng.value("ready", json::object()).value("path", "/health");
    out.ready_timeout_s = eng.value("ready", json::object()).value("timeout_s", 120);

    const vars_t vars = {
        {"exe", exe.string()}, {"engine_dir", engine_real.string()}, {"model_path", model_real.string()}, {"model", model},
        {"version", version}, {"gpus", gpus_var(r, d->data["platforms"], h)}, {"state_dir", d->state_dir().string()},
        {"entry", r.value("entry", "model.safetensors")},
    };
    std::vector<std::string> argv;
    if (builtin) {
        out.engine = "llama-self";
        out.ready_timeout_s = std::max(out.ready_timeout_s, 600); // a big GGUF can take a while to load
        argv = {self_exe(), "--host", "{host}", "--port", "{port}", "--offline"};
    } else {
        out.engine = eng_name;
        fs::create_directories(d->state_dir());
        argv = render_words(eng["cmd"], vars);
    }
    for (const auto & a : recipe_args) argv.push_back(render_word(a, vars));
    out.cmd = join_cmd(argv);
    return out;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
// Selection of GPUs for the engine {gpus} placeholder, on synthetic hosts.
// Build (from the repo root, with a built tree in BUILD):
//   g++ -std=c++17 -Itools/shim -Itools/server -Icommon -Iinclude -Iggml/include -Ivendor EXTERNAL/tests/gpu_select_test.cpp tools/shim/server-hw.cpp -LBUILD/bin -lggml -lggml-base -lllama-common -Wl,-rpath,BUILD/bin -o gpu_select_test && ./gpu_select_test
#include "server-hw.h"
#include <nlohmann/json.hpp>
#include <cstdio>
using json = nlohmann::ordered_json;
static int fails = 0;
static void check(const char * n, std::vector<size_t> got, std::vector<size_t> want) {
    bool ok = got == want; if (!ok) fails++;
    printf("%s %s", ok ? "PASS" : "FAIL", n);
    if (!ok) { printf("  got:"); for (auto g : got) printf(" %zu", g); }
    printf("\n");
}
static void check_match(const char * n, bool got, bool want, const std::string & reason, const char * need_in_reason = "") {
    bool ok = got == want && (!*need_in_reason || reason.find(need_in_reason) != std::string::npos); if (!ok) fails++;
    printf("%s %s", ok ? "PASS" : "FAIL", n);
    if (!ok) printf("  got:%d reason:%s", (int) got, reason.c_str());
    printf("\n");
}
static server_hw_gpu gpu(const char * vendor, const char * dev, const char * name, uint64_t mb, bool igpu = false) {
    server_hw_gpu g; g.vendor = vendor; g.pci_device_id = dev; g.name = name; g.vram_total = mb * 1024 * 1024; g.integrated = igpu; return g;
}
int main() {
    json plat = {{"gb202", {{"vendor","0x10de"},{"pci_ids",{"0x2bb4","0x2b85"}}}}, {"gb203", {{"vendor","0x10de"},{"pci_ids",{"0x2c02"}}}}};
    server_hw_info hw; hw.os = "linux"; hw.arch = "x86_64"; hw.ram_total = 64ull << 30;
    // AMD iGPU first, then a 5080 (gb203), then a PRO 6000 (gb202), then a 5090 (gb202)
    hw.gpus = { gpu("0x1002","0x164e","Radeon",512,true), gpu("0x10de","0x2c02","5080",16000),
                gpu("0x10de","0x2bb4","PRO 6000",97000), gpu("0x10de","0x2b85","5090",32000) };

    check("first matching gpu, index counts only NVIDIA", server_hw_select_gpus({{"gpu", {{"platform", {"gb202"}}}}}, plat, hw), {1});
    check("count 2 takes two matching gpus", server_hw_select_gpus({{"gpu", {{"platform", {"gb202"}},{"count",2}}}}, plat, hw), {1, 2});
    check("vram_mb_min prefers the gpu with enough memory", server_hw_select_gpus({{"gpu", {{"platform", {"gb202"}}}},{"vram_mb_min",90000}}, plat, hw), {1});
    server_hw_info b = hw; std::swap(b.gpus[2], b.gpus[3]); // 5090 before PRO 6000
    check("memory requirement skips a smaller matching gpu", server_hw_select_gpus({{"gpu", {{"platform", {"gb202"}}}},{"vram_mb_min",90000}}, plat, b), {2});
    check("platform that matches nothing gives none", server_hw_select_gpus({{"gpu", {{"platform", {"gb10"}}}}}, plat, hw), {});
    check("no gpu rule picks the gpu with most memory", server_hw_select_gpus(json::object(), plat, hw), {1});
    check("gpu rule on vendor only", server_hw_select_gpus({{"gpu", {{"vendor","0x1002"}}}}, plat, hw), {0});
    check("no gpus at all gives none", server_hw_select_gpus(json::object(), plat, server_hw_info{}), {});

    // desktop: a 5090 (32 GB) plus an Intel iGPU on a 64 GB box (iGPU memory is host RAM)
    server_hw_info d; d.os = "windows"; d.arch = "x86_64"; d.ram_total = 64ull << 30;
    d.gpus = { gpu("0x8086","0x7d67","Intel Graphics",128,true), gpu("0x10de","0x2b85","5090",32000) };
    std::string why;
    check("no gpu rule: the dGPU is chosen over a larger iGPU pool", server_hw_select_gpus(json::object(), plat, d), {0});
    check("gpu rule gb202 picks the 5090 (NVIDIA index 0, not the Intel adapter)", server_hw_select_gpus({{"gpu", {{"platform", {"gb202"}}}}}, plat, d), {0});
    bool ok = server_hw_match({{"gpu", {{"platform", {"gb202"}}}},{"vram_mb_min",40000}}, plat, {}, d, why);
    check_match("vram floor 40000 with a gb202 rule is not met by the 5090 although the iGPU shares host RAM", ok, false, why, "matching GPU has 32000");
    ok = server_hw_match({{"vram_mb_min",40000}}, plat, {}, d, why);
    check_match("vram floor 40000 with no gpu rule is not met by the dGPU either", ok, false, why, "best GPU has 32000");
    ok = server_hw_match({{"gpu", {{"platform", {"gb202"}}}},{"vram_mb_min",30000}}, plat, {}, d, why);
    check_match("vram floor 30000 with a gb202 rule is met by the 5090", ok, true, why);
    server_hw_info sp = d; sp.gpus = { gpu("0x10de","0x2e3a","Spark",112000,true) };
    ok = server_hw_match({{"vram_mb_min",50000}}, plat, {}, sp, why);
    check_match("an iGPU-only host still counts its shared pool (Spark, 112,000 MB)", ok, true, why);

    // a rule that names no vendor, platform or name never counts an iGPU
    // same vendor for both so the vendor-relative index tells them apart: NVIDIA iGPU first, then the dGPU
    server_hw_info d3 = d; d3.gpus = { gpu("0x10de","0x2e3a","Spark-like iGPU",112000,true), gpu("0x10de","0x2b85","5090",32000) };
    check("anonymous gpu rule picks the dGPU, not the iGPU listed first", server_hw_select_gpus({{"gpu", json::object()}}, plat, d3), {1});
    check("anonymous rule with count 2 finds only the dGPU", server_hw_select_gpus({{"gpu", {{"count",2}}}}, plat, d3), {1});
    ok = server_hw_match({{"gpu", {{"count",2}}}}, plat, {}, d, why);
    check_match("count 2 anonymous rule is not met by dGPU + iGPU", ok, false, why, "found 1");
    check("integrated true selects the iGPU", server_hw_select_gpus({{"gpu", {{"integrated", true}}}}, plat, d3), {0});
    check("integrated false selects the dGPU", server_hw_select_gpus({{"gpu", {{"integrated", false}}}}, plat, d3), {1});
    check("vendor rule still matches an iGPU of that vendor", server_hw_select_gpus({{"gpu", {{"vendor","0x8086"}}}}, plat, d), {0});
    ok = server_hw_match({{"gpu", json::object()}}, plat, {}, sp, why);
    check_match("an anonymous rule is not met by an iGPU-only host", ok, false, why);
    ok = server_hw_match({{"gpu", {{"integrated", true}}}}, plat, {}, sp, why);
    check_match("integrated true is met by the Spark's iGPU", ok, true, why);

    // the integrated pool = the OS budget (Windows) or the backend's total, no percentage rule
    const uint64_t MB = 1024 * 1024;
    server_hw_info ws = d;  // Windows RTX Spark 128 GB: 64 GB host RAM, 64 GB carve-out (measured numbers)
    ws.ram_total = 65467 * MB;
    server_hw_gpu wg = gpu("0x10de", "0x2e3a", "RTX Spark", 112301, true);
    wg.vram_dedicated = 63986 * MB; wg.vram_shared = 49083 * MB;
    ws.gpus = { wg };
    check_match("Windows RTX Spark 128 GB: pool is ggml's 112,301 MB (carve-out + 80% of host would be 116,360)", server_hw_gpu_pool(wg, ws) == 112301 * MB, true, why);
    ok = server_hw_match({{"vram_mb_min", 90000}}, plat, {}, ws, why);
    check_match("Windows RTX Spark 128 GB meets a 90,000 MB floor", ok, true, why);
    ok = server_hw_match({{"vram_mb_min", 113000}}, plat, {}, ws, why);
    check_match("Windows RTX Spark 128 GB does not meet a 113,000 MB floor", ok, false, why, "has 112301");
    server_hw_info dg = d;  // Linux DGX Spark: no carve-out, ggml reports all 124,607 MB
    dg.ram_total = 124607 * MB;
    server_hw_gpu gg = gpu("0x10de", "0x2e12", "GB10", 124607, true);
    dg.gpus = { gg };
    check_match("DGX Spark 128 GB (Linux): pool is ggml's total, the whole host RAM, no percentage rule", server_hw_gpu_pool(gg, dg) == 124607 * MB, true, why);
    server_hw_gpu gz = gpu("0x10de", "0x2e3a", "RTX Spark", 0, true);
    gz.vram_dedicated = 63986 * MB;
    server_hw_info wz = ws; wz.gpus = { gz };
    check_match("nothing known about its memory: pool is carve-out + host RAM", server_hw_gpu_pool(gz, wz) == 63986 * MB + 65467 * MB, true, why);
    // no backend (mem_source dxgi): the OS figure dedicated + shared, capped at carve-out + 80% of host RAM
    server_hw_gpu gd = gpu("0x10de", "0x2e3a", "RTX Spark", 63986, true);
    gd.vram_dedicated = 63986 * MB; gd.vram_shared = 49083 * MB; gd.mem_source = "dxgi";
    server_hw_info wd = ws; wd.gpus = { gd };
    check_match("no backend, Windows RTX Spark 128 GB: pool = DXGI dedicated + shared, 113,069 MB (driver allows 112,302)", server_hw_gpu_pool(gd, wd) == (63986 + 49083) * MB, true, why);
    ok = server_hw_match({{"vram_mb_min", 100000}}, plat, {}, wd, why);
    check_match("no backend, Windows RTX Spark 128 GB meets a 100,000 MB floor", ok, true, why);
    gd.vram_budget = 112301 * MB; // the OS local budget equals CUDA's total
    check_match("no backend, RTX Spark 128 GB: pool = OS budget 112,301 MB, equal to cudaMemGetInfo", server_hw_gpu_pool(gd, wd) == 112301 * MB, true, why);
    server_hw_gpu gb = gd; gb.vram_budget = 120000 * MB; // a budget above carve-out + 80% of RAM (116,360) is not capped
    check_match("Windows with an OS budget: no 80% cap (120,000 MB stays)", server_hw_gpu_pool(gb, wd) == 120000 * MB, true, why);
    server_hw_gpu gk = gpu("0x10de", "0x2e3a", "RTX Spark", 112301, true); gk.mem_source = "ggml"; gk.vram_budget = 120000 * MB;
    check_match("OS budget above the backend's total: the backend's total wins", server_hw_gpu_pool(gk, wd) == 112301 * MB, true, why);
    server_hw_gpu gs = gpu("0x10de", "0x2e3a", "RTX Spark", 24562, true);
    gs.vram_dedicated = 24562 * MB; gs.vram_shared = 21836 * MB; gs.mem_source = "dxgi";
    server_hw_info wss = ws; wss.ram_total = 29100 * MB; wss.gpus = { gs };
    check_match("no backend: the carve-out alone (24,562 MB) is no longer the pool", server_hw_gpu_pool(gs, wss) > 24562 * MB, true, why);
    server_hw_gpu gn = gpu("0x10de", "0x31c2", "GB300", 256401, false); gn.mem_source = "nvml";
    server_hw_info wn = ws; wn.gpus = { gn };
    ok = server_hw_match({{"vram_mb_min", 240000}}, plat, {}, wn, why);
    check_match("no backend, NVML-sized GB300 meets 240,000 MB", ok, true, why);
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}

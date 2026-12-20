// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#include "server-hw.h"

#include "ggml-backend.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>

#if !defined(_WIN32)
#   include <dlfcn.h>
#endif
#if defined(_WIN32)
#   define WIN32_LEAN_AND_MEAN
#   define NOMINMAX
#   include <windows.h>
#   include <dxgi.h>
#   include <setupapi.h>
#endif

using json = nlohmann::ordered_json;

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

static std::string hex(uint32_t v, int digits) {
    char buf[16];
    snprintf(buf, sizeof(buf), "0x%0*x", digits, v);
    return buf;
}

#if defined(__linux__)
static bool read_sysfs_hex(const std::filesystem::path & p, uint32_t & out) {
    std::ifstream f(p);
    std::string s;
    if (!(f >> s)) {
        return false;
    }
    char * end = nullptr;
    out = (uint32_t) strtoul(s.c_str(), &end, 16);
    return end != s.c_str();
}

static void probe_sysfs(std::vector<server_hw_gpu> & gpus) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
        uint32_t cls = 0, ven = 0, dev = 0;
        if (!read_sysfs_hex(e.path() / "class", cls) || (cls >> 16) != 0x03) {
            continue; // display controllers only: VGA (0x0300) and 3D (0x0302)
        }
        if (!read_sysfs_hex(e.path() / "vendor", ven) || !read_sysfs_hex(e.path() / "device", dev)) {
            continue;
        }
        if (ven == 0x1414) {
            continue; // Microsoft virtual adapter (WSL2 /dev/dxg), not a PCI GPU
        }
        server_hw_gpu g;
        g.vendor        = hex(ven, 4);
        g.pci_device_id = hex(dev, 4);
        g.pci_bus_id    = lower(e.path().filename().string());
        g.source        = "sysfs";
        uint32_t sv = 0, sd = 0, rev = 0;
        if (read_sysfs_hex(e.path() / "subsystem_vendor", sv) && read_sysfs_hex(e.path() / "subsystem_device", sd)) {
            g.subsystem_id = hex((sd << 16) | sv, 8);
        }
        if (read_sysfs_hex(e.path() / "revision", rev)) {
            g.revision = rev;
        }
        gpus.push_back(std::move(g));
    }
}
#endif

#if defined(_WIN32)
static std::string narrow(const wchar_t * w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) {
        WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    }
    return s;
}

// PCI location of an adapter through the graphics kernel thunks (gdi32), declared here
// because d3dkmthk.h is not in the user mode SDK headers. Returns "" on failure.
// integrated is set when the adapter type says HybridIntegrated (an iGPU sharing host memory)
static std::string dxgi_bus_id(const LUID & luid, bool & integrated, uint64_t & budget, uint64_t & usage) {
    struct open_t  { LUID luid; UINT handle; };
    struct query_t { UINT handle; UINT type; void * data; UINT size; };
    struct addr_t  { UINT bus, device, function; };
    struct type_t  { UINT flags; };
    struct close_t { UINT handle; };
    struct vmem_t  { HANDLE process; UINT handle; UINT group; UINT64 budget, usage, reservation, available; UINT physical; };
    constexpr UINT QUERY_ADAPTERADDRESS = 6;
    constexpr UINT QUERY_ADAPTERTYPE    = 15;
    constexpr UINT FLAG_HYBRID_INTEGRATED = 1u << 5;
    HMODULE gdi = LoadLibraryA("gdi32.dll");
    if (!gdi) {
        return "";
    }
    using open_fn  = LONG(WINAPI *)(open_t *);
    using query_fn = LONG(WINAPI *)(query_t *);
    using close_fn = LONG(WINAPI *)(close_t *);
    using vmem_fn  = LONG(WINAPI *)(vmem_t *);
    auto fn_open  = (open_fn)  GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid");
    auto fn_query = (query_fn) GetProcAddress(gdi, "D3DKMTQueryAdapterInfo");
    auto fn_close = (close_fn) GetProcAddress(gdi, "D3DKMTCloseAdapter");
    auto fn_vmem  = (vmem_fn)  GetProcAddress(gdi, "D3DKMTQueryVideoMemoryInfo");
    std::string out;
    open_t o = { luid, 0 };
    if (fn_open && fn_query && fn_close && fn_open(&o) == 0) {
        addr_t a = {};
        query_t q = { o.handle, QUERY_ADAPTERADDRESS, &a, sizeof(a) };
        if (fn_query(&q) == 0 && a.device != 0xffff) { // 0xffff: no PCI location (virtual adapter)
            char buf[32];
            // Windows packs the PCI domain into the high bits of the bus number
            snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", (a.bus >> 8) & 0xffff, a.bus & 0xff, a.device, a.function);
            out = buf;
        }
        type_t t = {};
        query_t qt = { o.handle, QUERY_ADAPTERTYPE, &t, sizeof(t) };
        if (fn_query(&qt) == 0 && (t.flags & FLAG_HYBRID_INTEGRATED)) {
            integrated = true;
        }
        // the local segment budget the OS grants this adapter; CUDA's cudaMemGetInfo total equals it on an integrated
        // GPU (integrated GB10: 112,301 MB both), with no ggml backend needed
        vmem_t vm = { GetCurrentProcess(), o.handle, 0 /* local */, 0, 0, 0, 0, 0 };
        if (fn_vmem && fn_vmem(&vm) == 0) {
            budget = vm.budget;
            usage  = vm.usage;
        }
        close_t c = { o.handle };
        fn_close(&c);
    }
    FreeLibrary(gdi);
    return out;
}

static void probe_dxgi(std::vector<server_hw_gpu> & gpus) {
    // load dxgi.dll at run time: no link dependency, and a missing DLL just means no GPUs
    HMODULE mod = LoadLibraryA("dxgi.dll");
    if (!mod) {
        return;
    }
    using create_t = HRESULT(WINAPI *)(REFIID, void **);
    auto create = (create_t) GetProcAddress(mod, "CreateDXGIFactory1");
    IDXGIFactory1 * factory = nullptr;
    if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), (void **) &factory)) && factory) {
        IDXGIAdapter1 * ad = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
            DXGI_ADAPTER_DESC1 d;
            if (SUCCEEDED(ad->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                server_hw_gpu g;
                g.vendor        = hex(d.VendorId, 4);
                g.pci_device_id = hex(d.DeviceId, 4);
                g.subsystem_id  = hex(d.SubSysId, 8);
                g.revision      = d.Revision;
                g.name          = narrow(d.Description);
                g.vram_total    = d.DedicatedVideoMemory;
                g.vram_dedicated = d.DedicatedVideoMemory;
                g.vram_shared    = d.SharedSystemMemory;
                uint64_t usage = 0;
                g.pci_bus_id    = dxgi_bus_id(d.AdapterLuid, g.integrated, g.vram_budget, usage);
                if (g.vram_budget > usage) {
                    g.vram_free = g.vram_budget - usage;
                }
                g.source        = "dxgi";
                g.mem_source    = "dxgi";
                // DXGI can list one physical GPU twice; the bus id tells a copy from a real second GPU
                // an adapter with no PCI location is a copy of an earlier one with the same identity
                const bool dup = std::any_of(gpus.begin(), gpus.end(), [&](const server_hw_gpu & o) {
                    return g.pci_bus_id.empty()
                        ? (o.vendor == g.vendor && o.pci_device_id == g.pci_device_id && o.subsystem_id == g.subsystem_id)
                        : o.pci_bus_id == g.pci_bus_id;
                });
                if (!dup) {
                    gpus.push_back(std::move(g));
                }
            }
            ad->Release();
        }
        factory->Release();
    }
    FreeLibrary(mod);
}

// A GPU that only ggml reports (a compute-only MCDM adapter such as the DGX Station GB300 is not listed by
// DXGI) has a PCI bus id but no PCI identity. Read it from the PnP device list (setupapi, loaded at run
// time): the PCI device of the same vendor at the same segment, bus, device and function. Windows packs
// the segment into the high bits of the bus number, as it does for DXGI adapters.
static void pnp_fill_identity(std::vector<server_hw_gpu> & gpus) {
    struct dev_t { uint32_t bus, dev, fn, ven, did, sub, rev; };
    std::vector<dev_t> devs;
    HMODULE mod = LoadLibraryA("setupapi.dll");
    if (!mod) {
        return;
    }
    using get_class_t = HDEVINFO(WINAPI *)(const GUID *, PCSTR, HWND, DWORD);
    using enum_t      = BOOL(WINAPI *)(HDEVINFO, DWORD, PSP_DEVINFO_DATA);
    using prop_t      = BOOL(WINAPI *)(HDEVINFO, PSP_DEVINFO_DATA, DWORD, PDWORD, PBYTE, DWORD, PDWORD);
    using destroy_t   = BOOL(WINAPI *)(HDEVINFO);
    auto get_class = (get_class_t) GetProcAddress(mod, "SetupDiGetClassDevsA");
    auto enum_dev  = (enum_t)      GetProcAddress(mod, "SetupDiEnumDeviceInfo");
    auto get_prop  = (prop_t)      GetProcAddress(mod, "SetupDiGetDeviceRegistryPropertyA");
    auto destroy   = (destroy_t)   GetProcAddress(mod, "SetupDiDestroyDeviceInfoList");
    if (get_class && enum_dev && get_prop && destroy) {
        HDEVINFO set = get_class(nullptr, "PCI", nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
        if (set != INVALID_HANDLE_VALUE) {
            SP_DEVINFO_DATA d;
            d.cbSize = sizeof(d);
            for (DWORD i = 0; enum_dev(set, i, &d); i++) {
                char ids[1024] = {};
                DWORD bus = 0, addr = 0;
                if (!get_prop(set, &d, SPDRP_HARDWAREID, nullptr, (PBYTE) ids, sizeof(ids) - 1, nullptr) ||
                    !get_prop(set, &d, SPDRP_BUSNUMBER,  nullptr, (PBYTE) &bus,  sizeof(bus),  nullptr) ||
                    !get_prop(set, &d, SPDRP_ADDRESS,    nullptr, (PBYTE) &addr, sizeof(addr), nullptr)) {
                    continue;
                }
                unsigned ven = 0, did = 0, sub = 0, rev = 0;
                if (sscanf(ids, "PCI\\VEN_%x&DEV_%x&SUBSYS_%x&REV_%x", &ven, &did, &sub, &rev) == 4) {
                    devs.push_back({ bus, addr >> 16, addr & 0xffff, ven, did, sub, rev });
                }
            }
            destroy(set);
        }
    }
    FreeLibrary(mod);
    for (auto & g : gpus) {
        unsigned dom = 0, bus = 0, dev = 0, fn = 0;
        if (!g.pci_device_id.empty() || g.pci_bus_id.empty() ||
            sscanf(g.pci_bus_id.c_str(), "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4) {
            continue;
        }
        const dev_t * hit = nullptr;
        int n = 0;
        for (const auto & c : devs) {
            if (c.ven == 0x10de && c.bus == ((dom << 8) | bus) && c.dev == dev && c.fn == fn) {
                hit = &c;
                n++;
            }
        }
        if (n == 1) {
            g.vendor        = hex(hit->ven, 4);
            g.pci_device_id = hex(hit->did, 4);
            g.subsystem_id  = hex(hit->sub, 8);
            g.revision      = hit->rev;
        }
    }
}
#endif

// add ggml memory (and name, type) to the OS identity. A GPU is joined by PCI bus id when both
// sides have one (Linux), else by name. A ggml GPU with no match is kept as identity-less.
// Memory and identity from the NVIDIA driver (NVML), loaded at run time. It needs no ggml backend, so a
// router built without CUDA still sizes discrete GPUs and sees compute-only adapters (DGX Station GB300).
// An integrated GPU is left alone: NVML reports only its carve-out there.
struct nvml_mem_t { unsigned long long total, free, used; };
struct nvml_pci_t { char legacy[16]; unsigned domain, bus, device, pci_device_id, pci_sub_system_id; char bus_id[32]; };

static void probe_nvml(std::vector<server_hw_gpu> & gpus) {
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("nvml.dll");
    if (!lib) {
        lib = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    }
#   define NVML_SYM(h, n) GetProcAddress(h, n)
#else
    void * lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
#   define NVML_SYM(h, n) dlsym(h, n)
#endif
    if (!lib) {
        return;
    }
    using init_t  = int (*)();
    using count_t = int (*)(unsigned *);
    using index_t = int (*)(unsigned, void **);
    using mem_t   = int (*)(void *, nvml_mem_t *);
    using pci_t   = int (*)(void *, nvml_pci_t *);
    using name_t  = int (*)(void *, char *, unsigned);
    auto init  = (init_t)  NVML_SYM(lib, "nvmlInit_v2");
    auto count = (count_t) NVML_SYM(lib, "nvmlDeviceGetCount_v2");
    auto index = (index_t) NVML_SYM(lib, "nvmlDeviceGetHandleByIndex_v2");
    auto memi  = (mem_t)   NVML_SYM(lib, "nvmlDeviceGetMemoryInfo");
    auto pcii  = (pci_t)   NVML_SYM(lib, "nvmlDeviceGetPciInfo_v3");
    auto namei = (name_t)  NVML_SYM(lib, "nvmlDeviceGetName");
    unsigned n = 0;
    if (init && count && index && memi && pcii && init() == 0 && count(&n) == 0) {
        for (unsigned i = 0; i < n; i++) {
            void * h = nullptr;
            nvml_pci_t pci = {};
            nvml_mem_t m = {};
            if (index(i, &h) != 0 || pcii(h, &pci) != 0 || memi(h, &m) != 0 || m.total == 0) {
                continue;
            }
            char bus[32];
            snprintf(bus, sizeof(bus), "%04x:%02x:%02x.0", pci.domain & 0xffff, pci.bus, pci.device);
            server_hw_gpu * g = nullptr;
            for (auto & c : gpus) {
                if (c.pci_bus_id == bus) {
                    g = &c;
                    break;
                }
            }
            if (g) {
                if (g->vram_total == 0 && !g->integrated) {
                    g->vram_total = m.total;
                    g->vram_free  = m.free;
                    g->mem_source = "nvml";
                }
                continue;
            }
            server_hw_gpu add;
            char name[96] = {};
            if (namei) {
                namei(h, name, sizeof(name));
            }
            add.vendor        = hex(pci.pci_device_id & 0xffff, 4);
            add.pci_device_id = hex(pci.pci_device_id >> 16, 4);
            add.subsystem_id  = hex(pci.pci_sub_system_id, 8);
            add.pci_bus_id    = bus;
            add.name          = name;
            add.vram_total    = m.total;
            add.vram_free     = m.free;
            add.source        = "nvml";
            add.mem_source    = "nvml";
            gpus.push_back(std::move(add));
        }
    }
}

static void enrich_from_ggml(server_hw_info & hw) {
    std::vector<bool> used(hw.gpus.size(), false);
    size_t ggml_rank = 0;
    std::vector<size_t> rank(hw.gpus.size(), SIZE_MAX); // position among ggml's GPUs, SIZE_MAX when ggml does not list it
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        const std::string bus  = props.device_id ? lower(props.device_id) : "";
        const std::string desc = props.description ? props.description : "";

        server_hw_gpu * g = nullptr;
        for (size_t k = 0; k < hw.gpus.size(); k++) {
            const auto & c = hw.gpus[k];
            const bool same = (!bus.empty() && c.pci_bus_id == bus) ||
                              (bus.empty() && !desc.empty() && !c.name.empty() && lower(c.name).find(lower(desc)) != std::string::npos);
            if (!used[k] && same) {
                used[k] = true;
                g = &hw.gpus[k];
                break;
            }
        }
        if (!g) {
            hw.gpus.emplace_back();
            used.push_back(true);
            rank.push_back(SIZE_MAX);
            g = &hw.gpus.back();
            g->source     = "ggml";
            g->pci_bus_id = bus;
        }
        rank[g - hw.gpus.data()] = ggml_rank++;
        hw.gpu_backend = true;
        g->name       = desc.empty() ? g->name : desc;
        g->vram_total = props.memory_total;
        g->mem_source = "ggml";
        g->vram_free  = props.memory_free;
        g->integrated = g->integrated || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    // GPU numbers handed to engines ({gpus}) are CUDA ordinals, which follow ggml's order, not the OS adapter
    // order (a DGX Station lists the RTX PRO 6000 first in DXGI but the GB300 is CUDA0). Order the GPUs as
    // ggml does; ones ggml does not list keep their relative order at the end.
    std::vector<size_t> idx(hw.gpus.size());
    for (size_t i = 0; i < idx.size(); i++) {
        idx[i] = i;
    }
    std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return rank[x] < rank[y]; });
    std::vector<server_hw_gpu> ordered;
    for (size_t i : idx) {
        ordered.push_back(std::move(hw.gpus[i]));
    }
    hw.gpus = std::move(ordered);
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        size_t free_ = 0, total = 0;
        ggml_backend_dev_memory(cpu, &free_, &total);
        hw.ram_total = total;
    }
}

server_hw_info server_hw_probe() {
    server_hw_info hw;
#if defined(_WIN32)
    hw.os = "windows";
#elif defined(__APPLE__)
    hw.os = "macos";
#else
    hw.os = "linux";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    hw.arch = "aarch64";
#else
    hw.arch = "x86_64";
#endif
#if defined(__linux__)
    probe_sysfs(hw.gpus);
#elif defined(_WIN32)
    probe_dxgi(hw.gpus);
#endif
    enrich_from_ggml(hw);
#if defined(_WIN32)
    pnp_fill_identity(hw.gpus); // ggml-only GPUs (no DXGI adapter) get their PCI identity here
#endif
    probe_nvml(hw.gpus); // memory (and compute-only GPUs) when no ggml backend reported them
    static std::once_flag warned;
    std::call_once(warned, [&]() {
        if (!hw.gpu_backend && !hw.gpus.empty()) {
            LOG_WRN("%s: this build has no GPU backend (ggml lists no GPU): GPU memory comes from the OS and the driver, the built-in "
                    "llama engine would run on the CPU; recipes that install their own llama-server package are not affected\n", __func__);
        }
    });
    return hw;
}

uint64_t server_hw_gpu_pool(const server_hw_gpu & g, const server_hw_info & hw) {
    if (!g.integrated) {
        return g.vram_total;
    }
    // Windows: the OS local video memory budget is what the driver allows the GPU (CUDA's cudaMemGetInfo total equals it
    // on an integrated GB10, 112,301 MB both), so it needs no share-of-RAM rule. The backend's total, when there is one and it
    // is lower, wins.
    if (g.vram_budget) {
        return (g.mem_source == "ggml" && g.vram_total) ? std::min(g.vram_total, g.vram_budget) : g.vram_budget;
    }
    // No OS figure (Linux, or Windows without the budget query): the backend's total, which on Linux is the whole host RAM
    // (DGX Spark 124,607 MB), or the OS dedicated + shared figure. Nothing known: the carve-out plus the host RAM.
    const uint64_t reported = g.mem_source == "dxgi" ? g.vram_dedicated + g.vram_shared : g.vram_total;
    return reported ? reported : g.vram_dedicated + hw.ram_total;
}

json server_hw_to_json(const server_hw_info & hw) {
    json gpus = json::array();
    for (const auto & g : hw.gpus) {
        json j = {
            {"name",       g.name},
            {"vram_mb",    g.vram_total / (1024 * 1024)},
            {"usable_mb",  server_hw_gpu_pool(g, hw) / (1024 * 1024)},
            {"dedicated_mb", g.vram_dedicated / (1024 * 1024)},
            {"shared_mb",    g.vram_shared / (1024 * 1024)},
            {"budget_mb",    g.vram_budget / (1024 * 1024)},
            {"free_vram_mb", g.vram_free / (1024 * 1024)},
            {"integrated", g.integrated},
            {"source",     g.source},
            {"memory_source", g.mem_source},
        };
        if (!g.vendor.empty())        j["vendor"]        = g.vendor;
        if (!g.pci_device_id.empty()) j["pci_device_id"] = g.pci_device_id;
        if (!g.subsystem_id.empty())  j["subsystem_id"]  = g.subsystem_id;
        if (!g.pci_bus_id.empty())    j["pci_bus_id"]    = g.pci_bus_id;
        gpus.push_back(std::move(j));
    }
    return {{"os", hw.os}, {"arch", hw.arch}, {"ram_mb", hw.ram_total / (1024 * 1024)}, {"gpu_backend", hw.gpu_backend}, {"gpus", gpus}};
}

static bool json_has(const json & arr, const std::string & v) {
    return arr.is_array() && std::any_of(arr.begin(), arr.end(), [&](const json & x) {
        return x.is_string() && lower(x.get<std::string>()) == lower(v);
    });
}

// does one GPU satisfy a platform id, through the catalog's platform table
static bool gpu_in_platform(const server_hw_gpu & g, const json & p) {
    if (!p.is_object() || g.vendor.empty() || g.pci_device_id.empty()) {
        return false;
    }
    return lower(p.value("vendor", "")) == g.vendor && json_has(p.value("pci_ids", json::array()), g.pci_device_id);
}

// does one GPU satisfy a rule {vendor, platform[], name_regex, integrated}; count and same_platform are
// checked by the caller. "integrated": true or false selects iGPUs or dGPUs explicitly. A rule that names
// no vendor, platform or name says nothing about which GPU it means, so it skips integrated GPUs (an
// iGPU is never counted by accident); name the vendor or platform, or set "integrated": true, to match one.
static bool gpu_matches_rule(const server_hw_gpu & g, const json & rule, const json & platforms) {
    if (rule.contains("integrated") && rule["integrated"].is_boolean()) {
        if (rule["integrated"].get<bool>() != g.integrated) {
            return false;
        }
    } else if (g.integrated && !rule.contains("vendor") && !rule.contains("platform") && !rule.contains("name_regex")) {
        return false;
    }
    if (rule.contains("vendor") && lower(rule["vendor"].get<std::string>()) != g.vendor) {
        return false;
    }
    if (rule.contains("platform")) {
        bool in_any = false;
        for (const auto & id : rule["platform"]) {
            const std::string key = id.get<std::string>();
            if (platforms.is_object() && platforms.contains(key) && gpu_in_platform(g, platforms[key])) {
                in_any = true;
                break;
            }
        }
        if (!in_any) {
            return false;
        }
    }
    if (rule.contains("name_regex") &&
        !std::regex_search(g.name, std::regex(rule["name_regex"].get<std::string>(), std::regex::icase))) {
        return false;
    }
    return true;
}

// largest number of GPUs matching the rule that share one PCI device id (one platform)
static size_t count_gpus(const server_hw_info & hw, const json & rule, const json & platforms, bool same_platform) {
    std::vector<std::pair<std::string, size_t>> groups;
    size_t total = 0;
    for (const auto & g : hw.gpus) {
        if (!gpu_matches_rule(g, rule, platforms)) {
            continue;
        }
        total++;
        auto it = std::find_if(groups.begin(), groups.end(), [&](const auto & e) { return e.first == g.pci_device_id; });
        if (it == groups.end()) {
            groups.emplace_back(g.pci_device_id, 1);
        } else {
            it->second++;
        }
    }
    if (!same_platform) {
        return total;
    }
    size_t best = 0;
    for (const auto & e : groups) {
        best = std::max(best, e.second);
    }
    return best;
}

std::vector<std::string> server_hw_resolve_ids(const json & hardware, const json & platforms, const server_hw_info & hw) {
    std::vector<std::string> ids;
    if (!hardware.is_array()) {
        return ids;
    }
    for (const auto & h : hardware) {
        if (!h.contains("match") || !h.contains("id")) {
            continue;
        }
        json rule = h["match"];
        if (h.contains("base_hardware")) {
            for (const auto & b : hardware) {
                if (b.value("id", "") == h["base_hardware"].get<std::string>() && b.contains("match")) {
                    rule = b["match"];
                    break;
                }
            }
        }
        const size_t need = h["match"].value("count", (size_t) 1);
        if (count_gpus(hw, rule, platforms, h["match"].value("same_platform", false)) >= need) {
            ids.push_back(h["id"].get<std::string>());
        }
    }
    return ids;
}

bool server_hw_match(
        const json & req,
        const json & platforms,
        const std::vector<std::string> & hardware_ids,
        const server_hw_info & hw,
        std::string & reason) {
    if (req.contains("os") && !json_has(req["os"], hw.os)) {
        reason = "os is " + hw.os;
        return false;
    }
    if (req.contains("arch") && !json_has(req["arch"], hw.arch)) {
        reason = "arch is " + hw.arch;
        return false;
    }
    if (req.contains("hardware")) {
        const bool ok = std::any_of(hardware_ids.begin(), hardware_ids.end(),
                [&](const std::string & id) { return json_has(req["hardware"], id); });
        if (!ok) {
            reason = "host matches none of the required hardware ids";
            return false;
        }
    }
    if (req.contains("gpu")) {
        const json & rule = req["gpu"];
        const size_t need = rule.value("count", (size_t) 1);
        const size_t n = count_gpus(hw, rule, platforms, false);
        if (n < need) {
            reason = "no matching GPU (need " + std::to_string(need) + ", found " + std::to_string(n) + ")";
            return false;
        }
    }
    if (req.contains("vram_mb_min")) {
        const uint64_t need = req["vram_mb_min"].get<uint64_t>() * 1024 * 1024;
        // memory of the GPU the recipe would run on: among the GPUs its gpu rule matches, or, with no
        // gpu rule, among the discrete GPUs (an iGPU counts only when there is no discrete one), so a
        // desktop iGPU sharing 80% of host RAM never stands in for the dGPU the recipe targets
        const bool has_rule = req.contains("gpu") && req["gpu"].is_object();
        const bool any_discrete = std::any_of(hw.gpus.begin(), hw.gpus.end(), [](const server_hw_gpu & g) { return !g.integrated; });
        uint64_t best = 0;
        for (const auto & g : hw.gpus) {
            if (has_rule ? !gpu_matches_rule(g, req["gpu"], platforms) : (any_discrete && g.integrated)) {
                continue;
            }
            best = std::max(best, server_hw_gpu_pool(g, hw));
        }
        if (best < need) {
            reason = "needs " + std::to_string(need / (1024 * 1024)) + " MB VRAM, the " + (has_rule ? "matching" : "best") + " GPU has " + std::to_string(best / (1024 * 1024));
            return false;
        }
    }
    if (req.contains("ram_mb_min")) {
        const uint64_t need = req["ram_mb_min"].get<uint64_t>() * 1024 * 1024;
        if (hw.ram_total < need) {
            reason = "needs " + std::to_string(need / (1024 * 1024)) + " MB RAM, the host has " + (hw.ram_total ? std::to_string(hw.ram_total / (1024 * 1024)) : std::string("an unknown amount"));
            return false;
        }
    }
    return true;
}

std::vector<size_t> server_hw_select_gpus(const json & req, const json & platforms, const server_hw_info & hw) {
    const bool has_rule = req.is_object() && req.contains("gpu") && req["gpu"].is_object();
    const json rule = has_rule ? req["gpu"] : json::object();
    const size_t need = has_rule ? std::max<size_t>(1, rule.value("count", (size_t) 1)) : 1;
    const uint64_t vram = (req.is_object() && req.contains("vram_mb_min") && req["vram_mb_min"].is_number_integer())
            ? (uint64_t) std::max<int64_t>(0, req["vram_mb_min"].get<int64_t>()) * 1024 * 1024 : 0;

    // with no gpu rule an iGPU is a candidate only when the host has no discrete GPU
    const bool any_discrete = std::any_of(hw.gpus.begin(), hw.gpus.end(), [](const server_hw_gpu & g) { return !g.integrated; });
    std::vector<size_t> cands;
    for (size_t i = 0; i < hw.gpus.size(); i++) {
        if (has_rule ? gpu_matches_rule(hw.gpus[i], rule, platforms) : !(any_discrete && hw.gpus[i].integrated)) {
            cands.push_back(i);
        }
    }
    auto pool = [&](size_t i) { return server_hw_gpu_pool(hw.gpus[i], hw); };
    if (!has_rule) {
        std::stable_sort(cands.begin(), cands.end(), [&](size_t a, size_t b) { return pool(a) > pool(b); });
    } else if (vram > 0) {
        std::stable_partition(cands.begin(), cands.end(), [&](size_t i) { return pool(i) >= vram; });
    }
    if (cands.size() > need) {
        cands.resize(need);
    }
    std::vector<size_t> out;
    for (size_t i : cands) {
        size_t rel = 0;
        for (size_t j = 0; j < i; j++) {
            if (hw.gpus[j].vendor == hw.gpus[i].vendor) {
                rel++;
            }
        }
        out.push_back(rel);
    }
    return out;
}

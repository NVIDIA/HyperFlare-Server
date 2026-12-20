// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <string>
#include <vector>

// Host hardware as the router sees it, used to match catalog recipes (requires.gpu).
// PCI identity comes from the OS (sysfs, DXGI), so no vendor library is needed.
// Memory comes from ggml, which covers every backend. A field the probe cannot fill stays
// 0 or empty, and a rule that needs it does not match.
struct server_hw_gpu {
    std::string vendor;          // PCI vendor id as "0x10de", empty if unknown
    std::string pci_device_id;   // "0x2bb4", empty if unknown
    std::string subsystem_id;    // "0x10e710de" (device << 16 | vendor), empty if unknown
    std::string pci_bus_id;      // "0000:01:00.0", empty if unknown
    std::string name;
    uint32_t    revision = 0;
    uint64_t    vram_total = 0;  // bytes; host memory when integrated
    uint64_t    vram_free  = 0;  // bytes
    uint64_t    vram_dedicated = 0; // bytes, DXGI dedicated memory (Windows only)
    uint64_t    vram_shared    = 0; // bytes, DXGI shared system memory (Windows only)
    uint64_t    vram_budget    = 0; // bytes, OS local video memory budget (Windows); what CUDA reports as total on an integrated GPU
    bool        integrated = false; // GPU shares host memory (ggml IGPU type or OS adapter type)
    std::string source;          // where the identity came from: sysfs, dxgi, ggml, nvml
    std::string mem_source;      // where vram_total came from: ggml (backend), dxgi (OS), nvml (driver), empty if unknown
};

struct server_hw_info {
    std::string os;              // windows, linux, macos
    std::string arch;            // x86_64, aarch64
    uint64_t    ram_total = 0;   // bytes
    bool        gpu_backend = false; // ggml lists at least one GPU device (this build has a GPU backend)
    std::vector<server_hw_gpu> gpus;
};

server_hw_info server_hw_probe();

// Memory a recipe may claim on this GPU: its own memory when discrete. Integrated: the OS local video memory budget (Windows),
// else the backend's total (all host RAM on Linux), else the OS dedicated + shared figure. No percentage rule.
uint64_t server_hw_gpu_pool(const server_hw_gpu & g, const server_hw_info & hw);

nlohmann::ordered_json server_hw_to_json(const server_hw_info & hw);

// Ids of the catalog's hardware[] entries this host satisfies. Each entry has a match rule
// {vendor, platform[], name_regex, count, same_platform}; an entry with base_hardware inherits the
// base rule and adds count (of GPUs sharing one platform when same_platform).
// platforms is the catalog's platform table: {id: {vendor, pci_ids[], sm[]}}.
std::vector<std::string> server_hw_resolve_ids(
        const nlohmann::ordered_json & hardware,
        const nlohmann::ordered_json & platforms,
        const server_hw_info & hw);

// Match requires.{os,arch,hardware,gpu,vram_mb_min,ram_mb_min} of one recipe against a probe.
// hardware_ids comes from server_hw_resolve_ids. On mismatch, reason says which rule failed.
bool server_hw_match(
        const nlohmann::ordered_json & requires_,
        const nlohmann::ordered_json & platforms,
        const std::vector<std::string> & hardware_ids,
        const server_hw_info & hw,
        std::string & reason);

// Which GPUs a recipe should run on, for the engine's {gpus} placeholder: the first requires.gpu.count
// (default 1) GPUs that match requires.gpu, those with enough memory for vram_mb_min first; with no
// gpu rule, the GPU with the most memory. An index counts only the GPUs of the same vendor, because
// a vendor runtime (CUDA) numbers its own devices only: an iGPU of another vendor does not shift it.
std::vector<size_t> server_hw_select_gpus(
        const nlohmann::ordered_json & requires_,
        const nlohmann::ordered_json & platforms,
        const server_hw_info & hw);

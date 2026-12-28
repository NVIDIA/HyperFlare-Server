// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
// Server-side half of the external engines: the member functions of server_models that only an external engine
// uses. They are kept out of server-models.cpp to keep the upstream file's diff small.

#include "server-common.h"
#include "server-models.h"

#include "arg.h"
#include "preset.h"

#include <mutex>
#include <optional>

void server_models::publish_event(const std::string & event, const std::string & id, const std::string & data_json) {
    notify_sse(event, id, data_json.empty() ? json() : json::parse(data_json));
}

void server_models::load_external(const std::string & name, const server_engine_spec & engine) {
    std::unique_lock<std::mutex> lk(mutex);
    cv.wait(lk, [this]() { return !is_reloading; });
    ready_timeouts.erase(name); // a new attempt

    auto it = mapping.find(name);
    if (it != mapping.end() && (it->second.meta.is_running() || it->second.meta.status == SERVER_MODEL_STATUS_DOWNLOADING)) {
        throw std::invalid_argument("model '" + name + "' is already running");
    }
    // a model of this name that was listed gives the name back when this one exits
    std::optional<server_model_meta> shadow;
    if (it != mapping.end()) {
        shadow = it->second.meta.is_spawned() ? it->second.shadow : std::optional<server_model_meta>(it->second.meta);
    }

    common_preset preset;
    preset.name = name;
    preset.set_option(ctx_preset, COMMON_ARG_PRESET_ENGINE,               engine.name);
    preset.set_option(ctx_preset, COMMON_ARG_PRESET_ENGINE_CMD,           engine.cmd);
    preset.set_option(ctx_preset, COMMON_ARG_PRESET_ARTIFACT,             engine.artifact);
    preset.set_option(ctx_preset, COMMON_ARG_PRESET_ENGINE_READY_PATH,    engine.ready_path);
    preset.set_option(ctx_preset, COMMON_ARG_PRESET_ENGINE_READY_TIMEOUT, std::to_string(engine.ready_timeout_s));

    server_model_meta meta;
    meta.source       = SERVER_MODEL_SOURCE_SPAWNED;
    meta.preset       = preset;
    meta.name         = name;
    meta.status       = SERVER_MODEL_STATUS_UNLOADED;
    meta.stop_timeout = DEFAULT_STOP_TIMEOUT;
    meta.update_args(ctx_preset, bin_path);
    meta.update_caps(base_params);

    instance_t inst;
    inst.subproc = std::make_shared<server_subproc>();
    inst.meta    = std::move(meta);
    inst.shadow  = std::move(shadow);
    mapping[name] = std::move(inst);
    lk.unlock();

    notify_sse("models_reload", "*");
    try {
        load(name);
    } catch (...) {
        std::lock_guard<std::mutex> lk_err(mutex);
        auto it_err = mapping.find(name);
        if (it_err != mapping.end() && it_err->second.meta.is_spawned() && !it_err->second.meta.is_running()) {
            if (it_err->second.shadow.has_value()) {
                it_err->second.meta = std::move(*it_err->second.shadow);
                it_err->second.shadow.reset();
            } else {
                mapping.erase(it_err);
            }
        }
        throw;
    }
}

void server_models::on_ready_timeout(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        it->second.meta.load_timed_out = true;
    }
    ready_timeouts.insert(name);
}

bool server_models::had_ready_timeout(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    return ready_timeouts.count(name) > 0;
}


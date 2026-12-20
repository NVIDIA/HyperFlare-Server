// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <utility>
#include <vector>

struct common_preset;

// External engine: a model served by a program other than llama-server, for example a vendor runtime.
//
// In router mode the engine is started from a command template, like a llama-server child. The router
// has no protocol with it: it polls an HTTP path until the engine answers 200, then proxies
// OpenAI-compatible requests to it. Nothing here is specific to one engine, an engine is just data
// (an INI preset section, later a catalog entry).
//
//   [my-model]
//   engine       = some-engine
//   engine-cmd   = /opt/some-engine/bin/run {artifact} --host {host} --port {port}
//   artifact     = org/my-model
//   engine-ready-path = /health
struct server_engine_spec {
    std::string name;                        // "" or "llama" is the built-in llama-server child
    std::string cmd;                         // command template
    std::string artifact;                    // what the engine loads, available as {artifact}
    std::string ready_path = "/health";      // polled until it answers 200
    int         ready_timeout_s = 120;       // the engine is killed if not ready by then; 0 waits with no timeout

    bool is_external() const {
        return !name.empty() && name != "llama";
    }
};

// split a command line on whitespace; "..." and '...' group words and are dropped from the result.
// there are no escape sequences, so a Windows path keeps its backslashes
std::vector<std::string> server_engine_split_cmd(const std::string & cmd);

// split the template first, then replace {key} by its value inside every word, so a value that
// contains spaces stays one argument
std::vector<std::string> server_engine_render_cmd(
        const std::string & cmd,
        const std::vector<std::pair<std::string, std::string>> & vars);

// read the engine keys of a preset (engine, engine-cmd, artifact, engine-ready-path, engine-ready-timeout)
// into out; out.name stays empty when the preset names no engine
void server_engine_from_preset(const common_preset & preset, const std::string & model_name, server_engine_spec & out);

// one readiness check: GET path on host:port, true once it answers 200. info receives the first entry of the
// engine's /v1/models as a JSON string (best effort, "{}" when it has none)
bool server_engine_probe_ready(const std::string & host, int port, const std::string & path, std::string & info_json);

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#include "server-engine.h"

#include "arg.h"
#include "common.h"
#include "log.h"
#include "preset.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>

std::vector<std::string> server_engine_split_cmd(const std::string & cmd) {
    std::vector<std::string> words;
    std::string cur;
    bool in_word = false;
    char quote   = 0;

    for (const char c : cmd) {
        if (quote) {
            if (c == quote) {
                quote = 0;
            } else {
                cur += c;
            }
        } else if (c == '"' || c == '\'') {
            quote   = c;
            in_word = true; // "" is an empty argument
        } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (in_word) {
                words.push_back(cur);
                cur.clear();
                in_word = false;
            }
        } else {
            cur += c;
            in_word = true;
        }
    }
    if (in_word) {
        words.push_back(cur);
    }
    return words;
}

std::vector<std::string> server_engine_render_cmd(
        const std::string & cmd,
        const std::vector<std::pair<std::string, std::string>> & vars) {
    std::vector<std::string> words = server_engine_split_cmd(cmd);
    for (auto & word : words) {
        for (const auto & [key, value] : vars) {
            const std::string token = "{" + key + "}";
            size_t pos = 0;
            while ((pos = word.find(token, pos)) != std::string::npos) {
                word.replace(pos, token.size(), value);
                pos += value.size();
            }
        }
    }
    return words;
}

void server_engine_from_preset(const common_preset & preset, const std::string & model_name, server_engine_spec & out) {
    std::string val;
    if (preset.get_option(COMMON_ARG_PRESET_ENGINE, val)) {
        out.name = string_strip(val);
    }
    if (preset.get_option(COMMON_ARG_PRESET_ENGINE_CMD, val)) {
        out.cmd = val;
    }
    if (preset.get_option(COMMON_ARG_PRESET_ARTIFACT, val)) {
        out.artifact = val;
    }
    if (preset.get_option(COMMON_ARG_PRESET_ENGINE_READY_PATH, val) && !val.empty()) {
        out.ready_path = val;
    }
    if (preset.get_option(COMMON_ARG_PRESET_ENGINE_READY_TIMEOUT, val)) {
        try {
            out.ready_timeout_s = std::max(0, std::stoi(val)); // 0: wait for the engine with no timeout
        } catch (...) {
            LOG_WRN("invalid engine-ready-timeout value '%s' for model '%s', using default %d seconds\n",
                val.c_str(), model_name.c_str(), out.ready_timeout_s);
        }
    }
}

bool server_engine_probe_ready(const std::string & host, int port, const std::string & path, std::string & info_json) {
    // short timeouts: the monitor thread watches every child
    httplib::Client cli(host, port);
    cli.set_connection_timeout(0, 200 * 1000);
    cli.set_read_timeout(1, 0);
    auto res = cli.Get(path);
    if (!res || res->status != 200) {
        return false;
    }
    nlohmann::ordered_json info = nlohmann::ordered_json::object();
    if (auto m = cli.Get("/v1/models"); m && m->status == 200) {
        try {
            auto body = nlohmann::ordered_json::parse(m->body);
            if (body.contains("data") && body.at("data").is_array() && !body.at("data").empty() && body.at("data").at(0).is_object()) {
                info = body.at("data").at(0);
                info.erase("permission");
            }
        } catch (const std::exception &) {
            // not JSON, the engine is ready anyway
        }
    }
    info_json = info.dump();
    return true;
}

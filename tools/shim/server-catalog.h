// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "server-hw.h"

#include <nlohmann/json_fwd.hpp>

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

struct common_params;
struct server_http_req;
struct server_http_res;
struct server_models;

// An error with an HTTP status and a type clients can act on, for example assets_incomplete.
struct server_catalog_error {
    int         status;
    std::string type;
    std::string message;
    std::vector<std::pair<std::string, std::string>> extra; // more string fields of the error object
};

// Catalog of models, recipes, engines, packages and checkpoints (see docs/external-engines/api.md).
// Loaded from local JSON files; later files win per key, recipes of the same model are merged, model fields come from the first file.
// The server never downloads, hashes or extracts anything. The catalog says what a recipe needs (engine package files,
// checkpoint files, each with url, size and sha256, pinned to a commit); the caller fetches and checks them, and gives the
// folders to a load.
class server_catalog {
public:
    server_catalog(const common_params & params);

    bool enabled() const { return !paths.empty(); }

    // --- view for GET /models/catalog ---
    // only_model / only_recipe narrow it to one entry (an unknown one is a 404); full_assets lists every file to download
    nlohmann::ordered_json catalog_view(bool all, int64_t vram_mb_override, const std::string & only_model = "",
                                        const std::string & only_recipe = "", bool full_assets = false);

    // --- recipes ---
    struct launch {
        std::string name;           // model name in the registry
        std::string recipe_id;
        std::string engine;         // engine name the router reports
        std::string cmd;            // command template, {host} and {port} left for the router
        std::string artifact;
        std::string ready_path;
        int         ready_timeout_s = 120;
    };
    // n_ctx and max_concurrency (0 = the recipe's own value) replace the recipe's flags through the
    // engine's ctx_args / concurrency_args; an engine without them answers unsupported_parameter.
    // pick the recipe (given, pinned by engine, or the best for this host), check the folders the caller gives
    // (engine_dir: the expanded engine package, model_path: the downloaded checkpoint files) and render the command.
    // Nothing is fetched. Throws server_catalog_error.
    launch prepare_load(const std::string & model, const std::string & recipe, const std::string & engine,
                    int64_t n_ctx, int64_t max_concurrency, const std::string & engine_dir, const std::string & model_path);

    bool has_model(const std::string & name) const;

    struct impl;

private:
    std::shared_ptr<impl> d;
    std::vector<std::string> paths;
};

// handlers for the catalog endpoints; they only exist when a catalog is loaded
struct server_catalog_routes {
    using handler_t = std::function<std::unique_ptr<server_http_res>(const server_http_req &)>;

    server_catalog_routes(const common_params & params, server_models & models);

    server_catalog catalog;

    handler_t get_catalog;
    // POST /models: the server does not download, the caller does
    handler_t post_models;
    // POST /models/load: handle the recipe form, else call the plain handler
    handler_t wrap_post_models_load(handler_t plain);

private:
    server_models & models;

    // what the last recipe-form load of each model asked for, kept in memory only, so a plain reload or an
    // autoload after an eviction renders the command again with the same choice
    struct load_request {
        std::string recipe;
        std::string engine;
        std::string engine_dir;
        std::string model_path;
        int64_t     n_ctx           = 0;
        int64_t     max_concurrency = 0;
        int         ready_timeout_s = -1; // -1: the recipe's own
    };
    std::mutex                          last_mtx;
    std::map<std::string, load_request> last_loads;
};

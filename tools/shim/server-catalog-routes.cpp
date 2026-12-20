// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#include "server-catalog.h"

#include "common.h"
#include "server-common.h"
#include "server-engine.h"
#include "server-http.h"
#include "server-models.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <mutex>
#include <optional>
#include <thread>

using njson = nlohmann::ordered_json;

static server_http_res_ptr reply(int status, const njson & body) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data   = body.dump();
    return res;
}

static server_http_res_ptr reply_error(const server_catalog_error & e) {
    njson err = {{"code", e.status}, {"message", e.message}, {"type", e.type}};
    for (const auto & [k, v] : e.extra) {
        err[k] = v;
    }
    return reply(e.status, {{"error", err}});
}

// turn every exception into an error response, so a handler never throws
static server_catalog_routes::handler_t guard(server_catalog_routes::handler_t fn) {
    return [fn = std::move(fn)](const server_http_req & req) -> server_http_res_ptr {
        try {
            return fn(req);
        } catch (const server_catalog_error & e) {
            return reply_error(e);
        } catch (const std::invalid_argument & e) {
            return reply_error({400, "invalid_request_error", e.what(), {}});
        } catch (const nlohmann::json::exception & e) {
            return reply_error({400, "invalid_request_error", std::string("bad request body: ") + e.what(), {}});
        } catch (const std::exception & e) {
            return reply_error({500, "server_error", e.what(), {}});
        }
    };
}

static bool flag(const server_http_req & req, const char * name) {
    const std::string v = req.get_param(name);
    return v == "1" || v == "true";
}

// ?wait=1 on a load: block until the model is loaded, or fail with why it did not come up: the exit code
// and the last lines the engine wrote (the failed status alone says no more than the exit code)
static void wait_until_loaded(server_models & models, const std::string & name, int ready_timeout_s) {
    // the router kills an engine at its ready timeout; wait a little longer so that kill is seen as the timeout, not as a crash
    // ready_timeout_s 0: the client asked for no timeout
    const auto deadline = ready_timeout_s > 0 ? std::chrono::steady_clock::now() + std::chrono::seconds(ready_timeout_s + 30)
                                              : std::chrono::steady_clock::time_point::max();
    bool was_up = false; // saw it loading, so an UNLOADED after that means the engine went away
    for (;;) {
        const auto m = models.get_meta(name);
        std::string what;
        std::string type = "model_load_failed";
        int status = 500;
        if (!m.has_value()) {
            what = "model " + name + " is gone";
        } else if (m->is_ready_or_sleep()) {
            return;
        } else if (m->status == SERVER_MODEL_STATUS_UNLOADED && (m->load_timed_out || models.had_ready_timeout(name))) {
            what = "model " + name + " was not ready after " + std::to_string(ready_timeout_s) + " s, the engine was stopped";
            type = "model_load_timeout";
            status = 504;
        } else if (m->status == SERVER_MODEL_STATUS_UNLOADED && (m->is_failed() || was_up)) {
            what = "model " + name + " did not load: the engine exited" + (m->exit_code != 0 ? " with code " + std::to_string(m->exit_code) : "");
        } else if (std::chrono::steady_clock::now() > deadline) {
            what = "model " + name + " was not ready after " + std::to_string(ready_timeout_s) + " s";
            type = "model_load_timeout";
            status = 504;
        } else {
            was_up = was_up || m->is_running() || m->status == SERVER_MODEL_STATUS_DOWNLOADING;
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            continue;
        }
        server_catalog_error e{status, type, what, {}};
        if (m.has_value()) {
            e.extra.emplace_back("model", name);
            e.extra.emplace_back("exit_code", std::to_string(m->exit_code));
        }
        if (auto ring = models.get_log_ring(name)) {
            std::lock_guard<std::mutex> lk(ring->mutex);
            std::string tail;
            const size_t n = ring->lines.size();
            for (size_t i = n > 15 ? n - 15 : 0; i < n; i++) {
                tail += ring->lines[i] + "\n";
            }
            if (!tail.empty()) e.extra.emplace_back("log_tail", tail);
        }
        throw e;
    }
}

// the body as an object, or null njson when it is empty or not JSON
static njson parse_body(const server_http_req & req) {
    try {
        njson b = njson::parse(req.body);
        return b.is_object() ? b : njson();
    } catch (...) {
        return njson();
    }
}

server_catalog_routes::server_catalog_routes(const common_params & params, server_models & models_)
    : catalog(params), models(models_) {
    get_catalog = guard([this](const server_http_req & req) {
        int64_t vram = 0;
        const std::string v = req.get_param("vram_mb");
        if (!v.empty()) {
            try { vram = std::stoll(v); } catch (...) { throw std::invalid_argument("vram_mb must be a number"); }
        }
        return reply(200, catalog.catalog_view(flag(req, "all"), vram, req.get_param("model"), req.get_param("recipe"), flag(req, "assets")));
    });

    post_models = guard([](const server_http_req &) -> server_http_res_ptr {
        throw server_catalog_error{409, "downloads_disabled",
            "this server does not download: fetch the files listed by GET /models/catalog?model=NAME&assets=1 and "
            "POST /models/load with engine_dir and model_path", {}};
    });
}

server_catalog_routes::handler_t server_catalog_routes::wrap_post_models_load(handler_t plain) {
    return guard([this, plain = std::move(plain)](const server_http_req & req) -> server_http_res_ptr {
        const njson body = parse_body(req);
        if (body.is_null()) {
            return plain(req);
        }
        const std::string model  = body.value("model", "");
        const std::string recipe = body.value("recipe", "");
        const std::string engine = body.value("engine", "");
        const auto existing = models.get_meta(model);
        // a stopped model that an earlier recipe load started: its choices are reused, what the body gives replaces them
        std::optional<load_request> again;
        if (recipe.empty() && engine.empty() && existing.has_value() && existing->is_spawned() && catalog.has_model(model) &&
            !existing->is_running() && existing->status != SERVER_MODEL_STATUS_DOWNLOADING) {
            std::lock_guard<std::mutex> lk(last_mtx);
            auto it = last_loads.find(model);
            if (it != last_loads.end()) again = it->second;
        }
        // the recipe form: asked for by a recipe, engine, folder or limit, or a catalog model the registry does not know yet
        const bool has_form = recipe.size() || engine.size() || body.contains("engine_dir") || body.contains("model_path") ||
                              body.contains("n_ctx") || body.contains("max_concurrency") || body.contains("ready_timeout_s");
        const bool recipe_form = again.has_value() || (catalog.has_model(model) && (has_form || !existing.has_value()));
        if (!recipe_form) {
            auto res = plain(req);
            if (flag(req, "wait") && res && res->status == 200 && !model.empty()) {
                // wait as long as the router does: an external engine's ready timeout; a llama-server child has none
                // and ends the wait itself, by its ready state or its exit
                const auto m = models.get_meta(model);
                wait_until_loaded(models, model, m.has_value() && m->is_external() ? m->engine.ready_timeout_s : 0);
            }
            return res;
        }
        if (model.empty()) {
            throw std::invalid_argument("model must be a non-empty string");
        }
        if (existing.has_value() && existing->is_running()) {
            throw server_catalog_error{400, "invalid_request_error", "model is already running", {}};
        }
        load_request lr;
        if (again.has_value()) {
            lr = *again;
        } else {
            lr.recipe = recipe;
            lr.engine = engine;
        }
        auto limit = [&](const char * key) -> int64_t {
            if (!body.contains(key) || body[key].is_null()) return 0;
            if (!body[key].is_number_integer() || body[key].get<int64_t>() <= 0) {
                throw std::invalid_argument(std::string(key) + " must be a positive integer");
            }
            return body[key].get<int64_t>();
        };
        auto path_field = [&](const char * key, std::string & out) {
            if (!body.contains(key) || body[key].is_null()) return;
            if (!body[key].is_string()) throw std::invalid_argument(std::string(key) + " must be a string");
            out = body[key].get<std::string>();
        };
        if (limit("n_ctx") > 0)           lr.n_ctx           = limit("n_ctx");
        if (limit("max_concurrency") > 0) lr.max_concurrency = limit("max_concurrency");
        path_field("engine_dir", lr.engine_dir);
        path_field("model_path", lr.model_path);
        // the app's own ready timeout, in seconds, for this load only: 0 means never time out
        if (body.contains("ready_timeout_s") && !body["ready_timeout_s"].is_null()) {
            if (!body["ready_timeout_s"].is_number_integer() || body["ready_timeout_s"].get<int64_t>() < 0) {
                throw std::invalid_argument("ready_timeout_s must be an integer of 0 or more (0: no timeout)");
            }
            lr.ready_timeout_s = (int) std::min<int64_t>(body["ready_timeout_s"].get<int64_t>(), 86400 * 30);
        }
        auto l = catalog.prepare_load(model, lr.recipe, lr.engine, lr.n_ctx, lr.max_concurrency, lr.engine_dir, lr.model_path);
        if (lr.ready_timeout_s >= 0) {
            l.ready_timeout_s = lr.ready_timeout_s;
        }
        {
            std::lock_guard<std::mutex> lk(last_mtx);
            last_loads[model] = lr;
        }
        server_engine_spec spec;
        spec.name            = l.engine;
        spec.cmd             = l.cmd;
        spec.artifact        = l.artifact;
        spec.ready_path      = l.ready_path;
        spec.ready_timeout_s = l.ready_timeout_s;
        models.load_external(l.name, spec);
        if (flag(req, "wait")) {
            wait_until_loaded(models, l.name, l.ready_timeout_s);
        }
        return reply(200, {{"success", true}, {"model", l.name}, {"recipe", l.recipe_id}, {"engine", l.engine}, {"ready_timeout_s", l.ready_timeout_s}});
    });
}

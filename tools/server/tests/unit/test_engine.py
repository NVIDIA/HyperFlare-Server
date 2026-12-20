# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Router mode with external engines: a model served by a program other than llama-server.

The engine is a small fake (fixtures/fake_engine.py). The tests check what the router does with
any engine, so nothing here depends on a real one.
"""
import os
import sys
import time

import pytest
from utils import *

server: ServerProcess

FAKE_ENGINE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "fake_engine.py")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()


def _q(path: str) -> str:
    return '"' + os.path.abspath(path) + '"'


def _preset(name: str, extra: str = "", artifact: str = "org/fake-model", engine_args: str = "") -> str:
    cmd = f'{_q(sys.executable)} {_q(FAKE_ENGINE)} --host {{host}} --port {{port}} --artifact {{artifact}} {engine_args}'
    return (
        f"[{name}]\n"
        f"engine = fake\n"
        f"engine-cmd = {cmd}\n"
        f"artifact = {artifact}\n"
        f"{extra}\n"
    )


def _write_preset(name: str, text: str) -> str:
    path = os.path.join(TMP_DIR, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def _model(model_id: str) -> dict:
    res = server.make_request("GET", "/models")
    assert res.status_code == 200
    for item in res.body.get("data", []):
        if item.get("id") == model_id:
            return item
    raise AssertionError(f"model {model_id} not found in /models")


def _wait_status(model_id: str, desired: set, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    item = {}
    while time.time() < deadline:
        item = _model(model_id)
        if item["status"]["value"] in desired:
            return item
        time.sleep(0.05)
    raise AssertionError(f"{model_id}: wanted {desired}, last status {item.get('status')}")


def test_engine_listed_with_engine_fields():
    global server
    server.models_preset = _write_preset("engine_listed.ini", _preset("fake-a"))
    server.start()
    item = _model("fake-a")
    assert item["status"]["value"] == "unloaded"
    assert item["engine"] == "fake"
    assert item["artifact"] == "org/fake-model"
    assert item["source"] == "preset"


def test_engine_load_chat_unload():
    global server
    server.models_preset = _write_preset("engine_load.ini", _preset("fake-a", engine_args="--ready-delay 1.5"))
    server.start()

    res = server.make_request("POST", "/models/load", data={"model": "fake-a"})
    assert res.status_code == 200
    # the engine is not ready for 1.5 s, the router must keep the model in loading until /health answers 200
    assert _model("fake-a")["status"]["value"] == "loading"
    item = _wait_status("fake-a", {"loaded"})
    # what the engine reports on /v1/models is shown, without its permission list
    assert item.get("max_model_len") == 4096
    assert "permission" not in item
    # the router's own fields win over the engine's
    assert item["id"] == "fake-a"

    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": "fake-a",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert res.status_code == 200
    assert res.body["choices"][0]["message"]["content"] == "fake:org/fake-model"
    # the request body is forwarded untouched
    assert res.body["echo_model_field"] == "fake-a"

    res = server.make_request("POST", "/models/unload", data={"model": "fake-a"})
    assert res.status_code == 200
    _wait_status("fake-a", {"unloaded"}, timeout=10)
    assert not _model("fake-a")["status"].get("failed")


def test_engine_autoload_on_request():
    global server
    server.models_preset = _write_preset("engine_autoload.ini", _preset("fake-auto"))
    server.start()
    assert _model("fake-auto")["status"]["value"] == "unloaded"
    res = server.make_request("POST", "/v1/chat/completions", data={
        "model": "fake-auto",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert res.status_code == 200
    assert res.body["choices"][0]["message"]["content"] == "fake:org/fake-model"
    assert _model("fake-auto")["status"]["value"] == "loaded"


def test_engine_without_command_fails_to_load():
    global server
    server.models_preset = _write_preset("engine_nocmd.ini", "[fake-nocmd]\nengine = fake\n")
    server.start()
    res = server.make_request("POST", "/models/load", data={"model": "fake-nocmd"})
    assert res.status_code != 200
    assert "engine-cmd" in json.dumps(res.body)
    assert _model("fake-nocmd")["status"]["value"] == "unloaded"


def test_engine_not_ready_in_time_is_killed():
    global server
    server.models_preset = _write_preset(
        "engine_timeout.ini",
        _preset("fake-slow", extra="engine-ready-timeout = 2", engine_args="--ready-delay 60"),
    )
    server.start()
    res = server.make_request("POST", "/models/load", data={"model": "fake-slow"})
    assert res.status_code == 200
    _wait_status("fake-slow", {"loading"}, timeout=5)
    item = _wait_status("fake-slow", {"unloaded"}, timeout=15)
    assert item["status"].get("failed") is True


def test_engine_that_exits_is_reported_failed():
    global server
    server.models_preset = _write_preset(
        "engine_exit.ini",
        _preset("fake-exit", engine_args="--ready-delay 60 --exit-after 1"),
    )
    server.start()
    res = server.make_request("POST", "/models/load", data={"model": "fake-exit"})
    assert res.status_code == 200
    item = _wait_status("fake-exit", {"unloaded"}, timeout=15)
    assert item["status"].get("failed") is True
    assert item["status"].get("exit_code") == 3


def test_engine_models_share_models_max():
    """an external engine counts as a model for --models-max, the oldest idle one is stopped"""
    global server
    text = _preset("fake-one", artifact="org/one") + "\n" + _preset("fake-two", artifact="org/two")
    server.models_preset = _write_preset("engine_max.ini", text)
    server.models_max = 1
    server.start()

    for name in ("fake-one", "fake-two"):
        res = server.make_request("POST", "/v1/chat/completions", data={
            "model": name,
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert res.status_code == 200
    _wait_status("fake-one", {"unloaded"}, timeout=15)
    assert _model("fake-two")["status"]["value"] == "loaded"

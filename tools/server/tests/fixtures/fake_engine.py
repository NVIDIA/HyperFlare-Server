#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""A stand-in for an external inference engine, used by the router tests (test_engine.py).

It is not llama-server and knows nothing about the router: it only serves an OpenAI-compatible
API on --host/--port, answers /health with 503 until --ready-delay seconds have passed, and prints
a line on stdout and one on stderr so the tests can check that the router treats them as logs.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--artifact", default="")
    ap.add_argument("--model-id", default="fake-engine-model")
    ap.add_argument("--ready-delay", type=float, default=0.0)
    ap.add_argument("--exit-after", type=float, default=0.0, help="exit with status 3 this many seconds after start")
    args = ap.parse_args()

    started = time.time()
    print("fake engine stdout line, not a router command", flush=True)
    print("fake engine stderr line", file=sys.stderr, flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # keep the test output quiet
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                ready = time.time() - started >= args.ready_delay
                self._send(200 if ready else 503, {"status": "ok" if ready else "loading"})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{
                    "id": args.model_id, "object": "model", "owned_by": "fake",
                    "max_model_len": 4096, "permission": [{"id": "x"}],
                }]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/v1/chat/completions":
                self._send(200, {
                    "object": "chat.completion", "model": args.model_id,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "fake:" + args.artifact}}],
                    "echo_model_field": body.get("model"),
                })
            else:
                self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    if args.exit_after > 0:
        threading.Timer(args.exit_after, lambda: (server.shutdown(), sys.exit(3))).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    sys.exit(3 if args.exit_after > 0 else 0)


if __name__ == "__main__":
    main()

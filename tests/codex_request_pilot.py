"""Loopback-only synthetic Responses protocol, executed inside a fresh network namespace."""

import http.server
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path


class Responses(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        size = int(self.headers["content-length"])
        if size > 2**20 or self.headers.get("Authorization"):
            self.send_error(403)
            return
        self.rfile.read(size)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if os.environ.get("TEST_REROUTE") == "1":
            self.send_header("openai-model", "gpt-0-other")
        self.end_headers()
        events = [
            ("response.created", {"response": {"id": "resp_1"}}),
            (
                "response.output_item.done",
                {
                    "item": {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "phase": "final_answer",
                        "content": [
                            {"type": "output_text", "text": '{"summary":"synthetic"}'}
                        ],
                    }
                },
            ),
            (
                "response.completed",
                {
                    "response": {
                        "id": "resp_1",
                        "usage": {
                            "input_tokens": 34,
                            "output_tokens": 11,
                            "total_tokens": 45,
                            "input_tokens_details": {"cached_tokens": 4},
                            "output_tokens_details": {"reasoning_tokens": 2},
                        },
                    }
                },
            ),
        ]
        for kind, data in events:
            self.wfile.write(
                (
                    "event: "
                    + kind
                    + "\ndata: "
                    + json.dumps({"type": kind, **data})
                    + "\n\n"
                ).encode()
            )
        self.wfile.flush()


def serve():
    if {name for _, name in socket.if_nameindex()} != {"lo"} or Path(
        "/tmp/codex/auth.json"
    ).exists():
        raise SystemExit(77)
    with http.server.HTTPServer(("127.0.0.1", 0), Responses) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args = sys.argv[1:] + [
            "-c",
            'model_provider="fixture"',
            "-c",
            'model_providers.fixture.name="Fixture"',
            "-c",
            f'model_providers.fixture.base_url="http://127.0.0.1:{server.server_port}/v1"',
            "-c",
            'model_providers.fixture.wire_api="responses"',
            "-m",
            "gpt-0-fixture",
            "-",
        ]
        raise SystemExit(subprocess.run(args, timeout=12, check=False).returncode)


if __name__ == "__main__":
    serve()

"""Serve the evidence dashboard on loopback, optionally with verified CPU inference."""
import argparse
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .review_demo import Demo, ROOT, add_options


class ReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, demo, **kwargs):
        self.demo = demo
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/api/status":
            self.send_json(200, {"live": self.demo is not None})
            return
        if path == "/":
            self.path = path = "/dashboard/index.html"
        target = (ROOT / path.lstrip("/")).resolve()
        allowed = ["dashboard", "paper/final", "results/review", "results/phase2_final_validation", "results/phase1", "review"]
        if (not any(target.is_relative_to(ROOT / name) for name in allowed)
                or not target.is_file() or target.suffix not in {".html", ".css", ".js", ".svg", ".png", ".pdf", ".json", ".csv", ".md", ".txt"}):
            self.send_error(404)
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/generate" or self.demo is None:
            self.send_error(404)
            return
        local_origin = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers.get("Origin", local_origin) != local_origin or self.headers.get_content_type() != "application/json":
            self.send_json(403, {"error": "Use the local dashboard to start inference."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 24000:
                raise ValueError("Request size exceeds the demo limit.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            with self.server.inference_lock:
                result = self.demo.run(data.get("variant"), data.get("prompt"), data.get("tokens"))
            self.send_json(200, result)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            self.send_json(400, {"error": str(exc)})
        except Exception as exc:
            self.log_error("Inference failed: %s", type(exc).__name__)
            self.send_json(500, {"error": "CPU inference failed. Verify local dependencies, tokenizer and checkpoint paths."})

    def do_HEAD(self):
        self.send_error(405)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--port", type=int, default=8174)
    parser.add_argument("--live", action="store_true", help="Enable CPU inference from verified local checkpoints")
    args = parser.parse_args()
    demo = Demo(args.checkpoints, args.tokenizer, args.threads) if args.live else None
    handler = partial(ReviewHandler, demo=demo)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server.inference_lock = threading.Lock()
        print(f"AIE417 research archive: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

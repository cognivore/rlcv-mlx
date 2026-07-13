"""Annotation UI server — stdlib HTTP, single-file frontend, every edit
persisted immediately (mtgbrain-style: the browser is a thin view over the
page JSONs on disk).
"""

from __future__ import annotations

import json
import threading
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import imaging, layout
from .project import Project

UI_PATH = Path(__file__).parent / "annotate_ui.html"

_write_lock = threading.Lock()


def _rotate_regions(regions: list[dict], turns: int) -> list[dict]:
    """Rotate normalized top-left rects by `turns` quarter-turns CW."""
    for _ in range(turns % 4):
        regions = [
            {**r, "x": 1.0 - r["y"] - r["h"], "y": r["x"], "w": r["h"], "h": r["w"]}
            for r in regions
        ]
    return regions


class Handler(BaseHTTPRequestHandler):
    def __init__(self, proj: Project, *args, **kwargs):
        self.proj = proj
        super().__init__(*args, **kwargs)

    def log_message(self, fmt, *args):  # quiet
        pass

    # -- helpers ------------------------------------------------------------

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _project_state(self) -> dict:
        pages = []
        for page_id in self.proj.page_ids():
            page = self.proj.page(page_id)
            pages.append({"id": page_id, **page})
        return {"name": self.proj.name, "meta": self.proj.meta(), "pages": pages}

    # -- routes --------------------------------------------------------------

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, UI_PATH.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/project":
            self._json(self._project_state())
        elif path.startswith("/img/"):
            page_id = path[len("/img/"):].removesuffix(".jpg")
            f = self.proj.preview_path(page_id)
            if f.exists():
                self._send(200, f.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"no preview", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?")[0]
        parts = [p for p in path.split("/") if p]
        try:
            with _write_lock:
                if path == "/api/meta":
                    meta = self._read_body()
                    self.proj.save_meta({**self.proj.meta(), **meta})
                    self._json({"ok": True})
                elif len(parts) == 4 and parts[:2] == ["api", "page"]:
                    page_id, action = parts[2], parts[3]
                    if page_id not in self.proj.page_ids():
                        self._json({"error": f"no such page {page_id}"}, 404)
                        return
                    getattr(self, f"_post_{action}", self._unknown)(page_id)
                else:
                    self._json({"error": "unknown route"}, 404)
        except Exception as e:  # surface errors to the UI instead of dying
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _unknown(self, page_id: str) -> None:
        self._json({"error": "unknown action"}, 404)

    def _post_regions(self, page_id: str) -> None:
        body = self._read_body()
        page = self.proj.page(page_id)
        page["regions"] = body.get("regions", [])
        self.proj.save_page(page_id, page)
        self._json({"ok": True})

    def _post_rotate(self, page_id: str) -> None:
        turns = int(self._read_body().get("turns", 1))
        page = self.proj.page(page_id)
        page["orientation"] = imaging.add_turns(page["orientation"], turns)
        page["regions"] = _rotate_regions(page.get("regions", []), turns)
        self.proj.save_page(page_id, page)
        self.proj.render_preview(page_id)
        self._json({"id": page_id, **self.proj.page(page_id)})

    def _post_detect(self, page_id: str) -> None:
        layout.detect_page(self.proj, page_id)
        self._json({"id": page_id, **self.proj.page(page_id)})


def serve(proj: Project, port: int = 7333, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, proj))
    url = f"http://127.0.0.1:{port}/"
    print(f"rlcv annotate: {proj.name} — {url}  (Ctrl-C to stop)")
    if open_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")

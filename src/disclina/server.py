"""A small local web server: forms in the browser, the calculation on this computer.

    disclina gui            # opens http://127.0.0.1:8765

Only the standard library is used. The server listens on the local machine only, runs one
calculation at a time and keeps results in memory until it is closed.
"""

from __future__ import annotations

import json
import queue
import re
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .web import app_page, report_page

MAX_UPLOAD = 500 * 1024 * 1024
JOBS: dict[str, dict] = {}
_Q: queue.Queue = queue.Queue()
_UPLOADS = Path(tempfile.gettempdir()) / "disclina_uploads"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


def friendly(exc: Exception) -> str:
    m = str(exc)
    if "no icosahedral operators" in m or "operators do not close" in m:
        return (
            "This structure file does not contain the 60 icosahedral copies of the capsid "
            "(the biological assembly). Please upload the assembly file, or use its PDB id."
        )
    if "cannot assemble a clash-free" in m:
        return "The 60 copies in this file do not form a closed capsid shell. " + m
    if "urlopen" in m or "Name or service" in m or "Connection" in m:
        return "Could not download the structure from the PDB. Check the internet connection."
    return f"{type(exc).__name__}: {m}"


def _worker():
    from .predict import predict

    while True:
        jid = _Q.get()
        job = JOBS[jid]
        job["status"] = "running"
        t0 = time.time()

        def say(msg, job=job, t0=t0):
            job["log"].append(f"{time.time() - t0:5.0f} s  {msg}")

        try:
            p = job["params"]
            if p["mode"] == "design":
                d = {k: v for k, v in p["design"].items() if v is not None}
                rep = predict(design=d, progress=say)
            else:
                rep = predict(
                    p["source"],
                    blind=bool(p.get("blind")),
                    k_N_per_m=p.get("k_N_per_m"),
                    progress=say,
                )
            job["result"] = rep.data
            job["status"] = "done"
            say("Done")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job["error"] = friendly(e)
            job["status"] = "error"


class Handler(BaseHTTPRequestHandler):
    server_version = "Disclina"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        charset = "; charset=utf-8" if ctype.startswith("text") or "json" in ctype else ""
        self.send_header("Content-Type", ctype + charset)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj))

    def _local_only(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost", "[::1]")

    def do_GET(self):
        if not self._local_only():
            return self._send(403, "forbidden", "text/plain")
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, app_page(), "text/html")
        if u.path == "/api/search":
            from .predict import search

            return self._json(search(parse_qs(u.query).get("q", [""])[0]))
        m = re.fullmatch(r"/api/job/([0-9a-f]+)(?:/(report\.html|report\.json))?", u.path)
        if m and m.group(1) in JOBS:
            job = JOBS[m.group(1)]
            if m.group(2) and job["status"] == "done":
                if m.group(2) == "report.html":
                    return self._send(200, report_page(job["result"]), "text/html")
                return self._send(200, json.dumps(job["result"]), "application/json")
            out = dict(status=job["status"], log=job["log"], error=job.get("error"))
            if job["status"] == "done":
                out["result"] = job["result"]
            return self._json(out)
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        if not self._local_only():
            return self._send(403, "forbidden", "text/plain")
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        if u.path == "/api/upload":
            if n > MAX_UPLOAD:
                return self._json(dict(error="File too large (limit 500 MB)."), 413)
            name = Path(parse_qs(u.query).get("name", ["structure.cif"])[0]).name
            _UPLOADS.mkdir(parents=True, exist_ok=True)
            dst = _UPLOADS / f"{uuid.uuid4().hex[:8]}-{_SAFE_NAME.sub('_', name)}"
            dst.write_bytes(self.rfile.read(n))
            return self._json(dict(path=str(dst)))
        if u.path == "/api/run":
            try:
                params = json.loads(self.rfile.read(n) or b"{}")
                if params.get("mode") not in ("pdb", "design"):
                    raise ValueError("bad request")
            except Exception:  # noqa: BLE001
                return self._json(dict(error="Could not read the request."), 400)
            jid = uuid.uuid4().hex[:12]
            JOBS[jid] = dict(params=params, status="queued", log=[], result=None)
            _Q.put(jid)
            return self._json(dict(job=jid))
        self._send(404, "not found", "text/plain")


def serve(port: int = 8765, open_browser: bool = True) -> None:
    threading.Thread(target=_worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Disclina is running at {url}  (press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()

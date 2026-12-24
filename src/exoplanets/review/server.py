"""The decision server: serves run_dir/review on 127.0.0.1 and records keep / reject / unsure decisions."""
import functools
import json
import os
import threading
import urllib.parse
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..search import read_candidates

VERDICTS = ("keep", "reject", "unsure")
BODY_MAX, NOTE_MAX = 65536, 2000


class Handler(SimpleHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        ok = (self.headers.get("Host") or "").lower() in (f"127.0.0.1:{self.server.port}",
                                                          f"localhost:{self.server.port}")
        if not ok:
            self._json(403, {"error": "bad Host header"})
        return ok

    def _path(self):
        return urllib.parse.urlsplit(self.path).path

    def do_GET(self):
        if not self._host_ok():
            return
        if self._path() == "/decisions.json":
            f = self.server.run_dir / "decisions.json"
            body = (f.read_text(encoding="utf-8") if f.exists() else "{}").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def do_HEAD(self):
        if self._host_ok():
            super().do_HEAD()

    def _body(self):
        """The decision in the request body as (id, verdict, note), or (status, reason) for a refusal."""
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return 415, "Content-Type must be application/json"
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            return 411, "Content-Length required"
        if int(length) > BODY_MAX:
            return 413, "body too large"
        try:
            d = json.loads(self.rfile.read(int(length)).decode("utf-8"))
        except ValueError:
            return 400, "body is not UTF-8 JSON"
        if not isinstance(d, dict) or not set(d) <= {"id", "verdict", "note"}:
            return 400, "body must be an object with id, verdict and note"
        note = d.get("note", "")
        if not isinstance(d.get("id"), str) or d["id"] not in self.server.ids:
            return 400, "unknown candidate id"
        if d.get("verdict") not in VERDICTS:
            return 400, "verdict must be keep, reject or unsure"
        if not isinstance(note, str) or len(note) > NOTE_MAX:
            return 400, f"note must be a string of at most {NOTE_MAX} characters"
        return d["id"], d["verdict"], note

    def do_POST(self):
        if not self._host_ok():
            return
        if self._path() != "/decision":
            return self._json(404, {"error": "not found"})
        got = self._body()
        if len(got) == 2:
            return self._json(got[0], {"error": got[1]})
        cid, verdict, note = got
        saved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        out = self.server.run_dir / "decisions.json"
        with self.server.lock:
            try:
                decisions = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
                if not isinstance(decisions, dict):
                    raise ValueError
            except ValueError:  # leave the file as it is for the user to repair
                return self._json(500, {"error": "decisions.json is not a JSON object; nothing was saved"})
            decisions[cid] = dict(verdict=verdict, note=note, saved_utc=saved)
            part = out.with_name(out.name + ".part")
            part.write_text(json.dumps(decisions, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
            os.replace(part, out)
        self._json(200, dict(ok=True, id=cid, verdict=verdict, saved_utc=saved))


def make_server(run_dir, port=8765):
    """A server bound to 127.0.0.1 only (port 0 picks a free one), serving run_dir/review."""
    run_dir = Path(run_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(run_dir / "review")))
    srv.daemon_threads = True
    srv.run_dir, srv.ids, srv.lock = run_dir, {c.id for c in read_candidates(run_dir)}, threading.Lock()
    srv.port = srv.server_address[1]
    return srv


def serve(run_dir, port=8765):
    srv = make_server(run_dir, port)
    print(f"Review page: http://127.0.0.1:{srv.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()

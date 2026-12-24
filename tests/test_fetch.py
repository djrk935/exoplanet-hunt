import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from urllib.error import HTTPError

from exoplanets import fetch
from exoplanets.fetch import download, local_path, s3_url

BODY = {"/a.fits": b"A" * 1000, "/b.fits": b"B" * 2000, "/c.fits": b"C" * 3000}


class Server:
    def __init__(self):
        self.hits = defaultdict(int)
        self.truncate_first = {"/c.fits"}
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.hits[self.path] += 1
                body = BODY.get(self.path)
                if body is None:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.path in outer.truncate_first and outer.hits[self.path] == 1:
                    self.wfile.write(body[:len(body) // 3])
                    self.close_connection = True
                    return
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path):
        return f"http://127.0.0.1:{self.httpd.server_port}{path}"


@pytest.fixture
def local_http_server():
    s = Server()
    yield s
    s.httpd.shutdown()
    s.httpd.server_close()
    s.thread.join()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch, "_sleep", lambda s: None)


def test_s3_url():
    assert s3_url(150428135, 1, "tess2018206045859-s0001-0000000150428135-0120-s_lc.fits") == \
        "https://stpubdata.s3.amazonaws.com/tess/public/tid/s0001/0000/0001/5042/8135/tess2018206045859-s0001-0000000150428135-0120-s_lc.fits"


def test_local_path(tmp_data):
    assert local_path("http://127.0.0.1:1/x/y.fits") == tmp_data / "raw" / "x" / "y.fits"
    assert local_path(s3_url(1, 2, "f.fits")) == tmp_data / "raw/tess/public/tid/s0002/0000/0000/0000/0001/f.fits"


def test_resume_and_truncation(local_http_server, tmp_data):
    s = local_http_server
    urls = [s.url(p) for p in ("/a.fits", "/b.fits", "/c.fits")]
    pa, pb, pc = (local_path(u) for u in urls)
    pa.parent.mkdir(parents=True)
    pa.write_bytes(BODY["/a.fits"])
    pb.with_suffix(".part").write_bytes(b"stale junk that is longer than nothing")
    paths = download(urls, workers=2)
    assert paths == [pa, pb, pc]
    assert all(p.exists() for p in paths) and not list(tmp_data.rglob("*.part"))
    assert [p.read_bytes() for p in paths] == [BODY[k] for k in ("/a.fits", "/b.fits", "/c.fits")]
    assert s.hits["/a.fits"] == 0 and s.hits["/b.fits"] == 1 and s.hits["/c.fits"] == 2


def test_404_fails_fast(local_http_server, tmp_data):
    s = local_http_server
    with pytest.raises(HTTPError) as e:
        download([s.url("/missing.fits")], retries=4)
    assert e.value.code == 404 and s.hits["/missing.fits"] == 1
    assert not list(tmp_data.rglob("*.fits"))


def test_download_dedupes_and_keeps_order(tmp_data, monkeypatch):
    calls = []

    def fake_get(url, retries, timeout):
        calls.append(url)
        return local_path(url)

    monkeypatch.setattr(fetch, "_get", fake_get)
    urls = ["http://h/b.fits", "http://h/a.fits", "http://h/b.fits"]
    paths = download(urls, workers=2)
    assert paths == [local_path(u) for u in urls] and paths[0] == paths[2]
    assert sorted(calls) == ["http://h/a.fits", "http://h/b.fits"]


def test_download_cancels_after_first_error(tmp_data, monkeypatch):
    calls = []

    def fake_get(url, retries, timeout):
        calls.append(url)
        raise RuntimeError("boom")

    monkeypatch.setattr(fetch, "_get", fake_get)
    with pytest.raises(RuntimeError, match="boom"):
        download([f"http://h/{i}.fits" for i in range(5)], workers=1)
    assert calls == ["http://h/0.fits"]

"""The single place for HTTP: certifi-verified TLS and the project User-Agent."""
import http.client
import ssl
import urllib.request
from pathlib import Path

import certifi

UA = "exoplanet-hunt/0.1"
CONTEXT = ssl.create_default_context(cafile=certifi.where())  # the system store lacks some roots (e.g. archive.stsci.edu)


def urlopen(url: str, timeout: float = 60, headers: dict | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout, context=CONTEXT)


def download_file(url: str, dest: Path, timeout: float = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    n = 0
    try:
        with urlopen(url, timeout) as r, open(part, "wb") as f:
            want = r.headers.get("Content-Length")
            while chunk := r.read(1 << 20):
                f.write(chunk)
                n += len(chunk)
        if want is not None and n != int(want):
            raise http.client.IncompleteRead(b"", int(want) - n)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)

"""The single place for HTTP: certifi-verified TLS and the project User-Agent."""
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
    with urlopen(url, timeout) as r, open(part, "wb") as f:
        f.write(r.read())
    part.replace(dest)

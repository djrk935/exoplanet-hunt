"""Resumable, threaded downloader for TESS light curves on the public S3 mirror."""
import http.client
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse

from . import config
from . import net

S3_ROOT = "https://stpubdata.s3.amazonaws.com/tess/public/tid"
_sleep = time.sleep  # patched in tests


def s3_url(tic: int, sector: int, filename: str) -> str:
    t = f"{tic:016d}"
    return f"{S3_ROOT}/s{sector:04d}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/{filename}"


def local_path(url: str) -> Path:
    return config.DATA_DIR / "raw" / urlparse(url).path.lstrip("/")


def _fetch_once(url: str, path: Path, timeout: float) -> None:
    part = path.with_suffix(".part")
    with net.urlopen(url, timeout) as r, open(part, "wb") as f:  # "wb" overwrites a stale .part
        want = r.headers.get("Content-Length")
        n = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            n += len(chunk)
    if want is not None and n != int(want):
        raise http.client.IncompleteRead(b"", int(want) - n)
    os.replace(part, path)


def _get(url: str, retries: int, timeout: float) -> Path:
    path = local_path(url)
    if path.exists():  # a final file only appears after a verified rename
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            _fetch_once(url, path, timeout)
            return path
        except Exception as e:
            if isinstance(e, HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429):
                e.close()
                raise  # permanent client error: fail fast
            if attempt == retries - 1:
                raise
            _sleep(2 ** attempt)


def download(urls: list[str], workers: int = 6, retries: int = 4, timeout: float = 60) -> list[Path]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda u: _get(u, retries, timeout), urls))

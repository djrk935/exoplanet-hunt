"""Resumable, threaded downloader for TESS light curves on the public S3 mirror."""
import http.client
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    """Each distinct URL once; the paths come back one per input URL, in order. The first error stops the
    downloads not yet started and is re-raised once the running ones finish."""
    stop = threading.Event()

    def job(u):
        if stop.is_set():
            return None
        try:
            return _get(u, retries, timeout)
        except BaseException:
            stop.set()  # a queued job could start before the cancel below lands
            raise

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, u): u for u in dict.fromkeys(urls)}
        done = {}
        try:
            for f in as_completed(futs):
                done[futs[f]] = f.result()
        except BaseException:
            stop.set()
            for f in futs:
                f.cancel()
            raise
    return [done[u] for u in urls]

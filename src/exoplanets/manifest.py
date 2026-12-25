"""Manifest of SPOC 2-minute light-curve files per star and sector."""
import os
import re
import warnings
from typing import Iterable
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from . import config
from .net import download_file

CURL_URL = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{n}_lc.sh"
FILE_RE = r"tess(\d{13})-s(\d{4})-(\d{16})-(\d{4})-s_lc\.fits"


def parse_curl_script(text: str) -> pd.DataFrame:
    # each script line names its file twice (-o and URL), so dedupe by filename
    rows = {m.group(0): (int(m.group(3)), int(m.group(2))) for m in re.finditer(FILE_RE, text)}
    df = pd.DataFrame({"tic": [v[0] for v in rows.values()], "sector": [v[1] for v in rows.values()],
                       "filename": list(rows)})
    return df.astype({"tic": np.int64, "sector": np.int16})


def build_manifest(sectors: Iterable[int]) -> pd.DataFrame:
    d = config.DATA_DIR / "manifest"
    frames = []
    for n in sectors:
        script = d / "scripts" / f"tesscurl_sector_{n}_lc.sh"
        if not script.exists():
            try:
                download_file(CURL_URL.format(n=n), script)
            except HTTPError as e:
                if e.code != 404:
                    raise
                warnings.warn(f"sector {n}: no download script (404), skipped")
                continue
        frames.append(parse_curl_script(script.read_text()))
    df = pd.concat(frames, ignore_index=True) if frames else parse_curl_script("")
    d.mkdir(parents=True, exist_ok=True)
    part = d / "files.parquet.part"
    df.to_parquet(part, index=False)
    os.replace(part, d / "files.parquet")
    return df


def star_table(files: pd.DataFrame) -> pd.DataFrame:
    t = files.groupby("tic")["sector"].apply(lambda s: sorted(int(x) for x in s)).rename("sectors").reset_index()
    t["n_sectors"] = t.sectors.map(len)
    return t.sort_values("n_sectors", ascending=False, kind="stable", ignore_index=True)[["tic", "n_sectors", "sectors"]]

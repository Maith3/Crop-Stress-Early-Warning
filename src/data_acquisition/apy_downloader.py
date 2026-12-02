"""Karnataka DES/APY agricultural statistics acquisition module."""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd
import requests

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def download_karnataka_apy(force: bool = False) -> Path:
    """Download DES/APY dataset and extract only Karnataka records."""
    cfg = load_all_configs()
    apy_cfg = cfg["dataset"]["datasets"]["apy"]
    state_target = cfg["settings"]["project"]["state_name"].strip().lower()

    out_csv = resolve_path(apy_cfg["raw_file"])
    meta_path = resolve_path(apy_cfg["metadata_file"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if out_csv.exists() and not force:
        logger.info("Karnataka APY raw file already exists at %s; skipping download.", out_csv)
        return out_csv

    url = apy_cfg["url"]
    logger.info("Downloading DES/APY agricultural statistics from %s ...", url)
    headers = {"User-Agent": "Karnataka-Crop-Stress-Research/1.0"}
    resp = requests.get(url, headers=headers, timeout=120)
    resp.raise_for_status()

    source_sha256 = hashlib.sha256(resp.content).hexdigest()
    df_all = pd.read_csv(io.BytesIO(resp.content))
    total_rows = len(df_all)

    if "state_name" not in df_all.columns:
        raise ValueError(f"Expected 'state_name' column in APY CSV, found: {list(df_all.columns)}")

    df_ka = df_all[df_all["state_name"].astype(str).str.strip().str.lower() == state_target].copy()
    if df_ka.empty:
        raise ValueError("Filtered Karnataka APY dataframe is empty.")

    df_ka.to_csv(out_csv, index=False)
    ka_sha256 = hashlib.sha256(out_csv.read_bytes()).hexdigest()

    provenance: Dict[str, object] = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "source_name": apy_cfg["source_name"],
        "source_url": url,
        "official_portal_reference": apy_cfg["official_portal"],
        "source_file_sha256": source_sha256,
        "karnataka_filtered_sha256": ka_sha256,
        "total_india_rows_in_source": int(total_rows),
        "karnataka_rows_extracted": int(len(df_ka)),
        "columns": list(df_ka.columns),
        "years_covered": sorted(df_ka["year"].dropna().astype(str).unique().tolist()),
        "n_unique_raw_districts": int(df_ka["district_name"].nunique()),
        "n_unique_raw_crops": int(df_ka["crop_name"].nunique()),
        "notes": (
            "UPAg official API (https://data.upag.gov.in/api/v1/openapi.json) requires OAuth2 "
            "credentials; legacy aps.dac.gov.in timed out. Used public DES/APY mirror retaining "
            "official state_code, district_code, crop_code, and consistent units."
        ),
    }
    meta_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    logger.info(
        "Saved %d Karnataka APY rows (%d districts, %d raw crops) to %s",
        len(df_ka),
        df_ka["district_name"].nunique(),
        df_ka["crop_name"].nunique(),
        out_csv,
    )
    return out_csv


if __name__ == "__main__":
    download_karnataka_apy()

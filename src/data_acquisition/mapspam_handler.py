"""MAPSPAM 2020 availability check and Karnataka extraction handler."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def check_and_extract_mapspam() -> Dict[str, object]:
    """Check for manually downloaded MAPSPAM 2020 files; extract Karnataka if present, else document blocker."""
    cfg = load_all_configs()
    ms_cfg = cfg["dataset"]["datasets"]["mapspam_2020"]
    ms_dir = resolve_path(ms_cfg["manual_dir"])
    ms_dir.mkdir(parents=True, exist_ok=True)
    status_path = ms_dir / "mapspam_status.json"

    zip_files = list(ms_dir.glob("*.zip")) + list(ms_dir.glob("*.tif"))
    if not zip_files:
        status = {
            "available": False,
            "reason": (
                "Harvard Dataverse DOI doi:10.7910/DVN/SWPENT enforces interactive Guestbook acceptance "
                "(HTTP 400: guestbookID 380) and cannot be downloaded programmatically without browser submission."
            ),
            "manual_instructions": (
                f"Download spam2020V2r2_global_physical_area.geotiff.zip and "
                f"spam2020V2r2_global_harvested_area.geotiff.zip manually from "
                f"https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/SWPENT "
                f"into {ms_dir} and re-run scripts/download_data.py."
            ),
            "fallback_spatial_cropland_mask": "ESA WorldCover 2021 10m cropland class (40) via Planetary Computer STAC",
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        logger.warning("MAPSPAM 2020 not present locally (Dataverse guestbook required); documented in %s", status_path)
        return status

    # If user placed GeoTIFF or zip files manually, extract Karnataka district crop shares
    boundaries = gpd.read_file(resolve_path(cfg["dataset"]["datasets"]["boundaries"]["raw_geojson"])).to_crs(epsg=4326)
    bbox = cfg["settings"]["study_bbox_epsg4326"]

    tif_paths = list(ms_dir.glob("*.tif"))
    for zf in ms_dir.glob("*.zip"):
        extract_dir = ms_dir / zf.stem
        if not extract_dir.exists():
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(extract_dir)
        tif_paths.extend(extract_dir.rglob("*.tif"))

    records = []
    for tif in tif_paths:
        with rasterio.open(tif) as src:
            win = from_bounds(bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"], transform=src.transform)
            arr = src.read(1, window=win).astype(np.float64)
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
            arr = np.where(arr < 0, np.nan, arr)
            win_tf = src.window_transform(win)
            shapes = [(g, i) for g, i in zip(boundaries.geometry, boundaries["district_idx"])]
            d_grid = rasterize(shapes, out_shape=arr.shape, transform=win_tf, fill=0, dtype="int32")
            for idx, d_name in zip(boundaries["district_idx"], boundaries["district_std"]):
                vals = arr[d_grid == idx]
                records.append(
                    {
                        "district_std": d_name,
                        "file": tif.name,
                        "sum_ha": float(np.nansum(vals)),
                    }
                )
    out_pq = resolve_path(cfg["settings"]["paths"]["interim_dir"]) / "mapspam_2020_karnataka.parquet"
    pd.DataFrame(records).to_parquet(out_pq, index=False)
    status = {"available": True, "output_parquet": str(out_pq), "n_tifs": len(tif_paths)}
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    check_and_extract_mapspam()

"""CHIRPS daily precipitation acquisition and district zonal aggregation for Karnataka."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_bounds

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _download_chirps_year(
    year: int,
    raw_dir: Path,
    iri_template: str,
    chc_template: str,
    bbox: dict,
    try_iri: bool = False,
) -> Path:
    out_nc = raw_dir / f"chirps_karnataka_{year}.nc"
    if out_nc.exists() and out_nc.stat().st_size > 10_000:
        return out_nc

    headers = {"User-Agent": "Karnataka-Crop-Stress-Research/1.0"}
    tmp_nc = raw_dir / f"_tmp_global_{year}.nc"
    if try_iri:
        iri_url = iri_template.format(year=year)
        try:
            resp = requests.get(iri_url, headers=headers, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 50_000:
                tmp_nc.write_bytes(resp.content)
                with xr.open_dataset(tmp_nc, engine="netcdf4") as ds:
                    ds.to_netcdf(out_nc)
                tmp_nc.unlink(missing_ok=True)
                return out_nc
        except Exception:
            pass

    chc_url = chc_template.format(year=year)
    for attempt in range(3):
        try:
            resp = requests.get(chc_url, headers=headers, timeout=180)
            resp.raise_for_status()
            tmp_nc.write_bytes(resp.content)
            with xr.open_dataset(tmp_nc, engine="netcdf4") as ds:
                sub = ds.sel(
                    longitude=slice(bbox["min_lon"], bbox["max_lon"]),
                    latitude=slice(bbox["min_lat"], bbox["max_lat"]),
                )
                sub.load()
                sub.to_netcdf(out_nc)
            tmp_nc.unlink(missing_ok=True)
            logger.info("Downloaded & clipped CHIRPS Karnataka slice for %d.", year)
            return out_nc
        except Exception as exc:
            logger.warning("CHIRPS %d attempt %d failed: %s", year, attempt + 1, exc)
            tmp_nc.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download CHIRPS year {year}")


def _build_district_label_grid(gdf: gpd.GeoDataFrame, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    dlon = float(np.abs(np.mean(np.diff(lons))))
    dlat = float(np.abs(np.mean(np.diff(lats))))
    west = float(lons.min() - dlon / 2.0)
    east = float(lons.max() + dlon / 2.0)
    south = float(lats.min() - dlat / 2.0)
    north = float(lats.max() + dlat / 2.0)
    transform = from_bounds(west, south, east, north, len(lons), len(lats))
    shapes = [(geom, idx) for geom, idx in zip(gdf.geometry, gdf["district_idx"])]
    mask = rasterize(
        shapes=shapes,
        out_shape=(len(lats), len(lons)),
        transform=transform,
        fill=0,
        all_touched=True,
        dtype="int32",
    )
    if lats[0] < lats[-1]:
        mask = np.flipud(mask)
    return mask


def acquire_and_aggregate_chirps(
    start_year: int | None = None,
    end_year: int | None = None,
    max_workers: int = 4,
    force: bool = False,
) -> Path:
    """Download Karnataka-only CHIRPS daily precipitation and aggregate to districts."""
    cfg = load_all_configs()
    chirps_cfg = cfg["dataset"]["datasets"]["chirps"]
    bbox = cfg["settings"]["study_bbox_epsg4326"]
    boundaries_path = resolve_path(cfg["dataset"]["datasets"]["boundaries"]["raw_geojson"])
    out_parquet = resolve_path(chirps_cfg["output_parquet"])
    raw_dir = resolve_path(cfg["settings"]["paths"]["raw_dir"]) / "chirps"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    if out_parquet.exists() and not force:
        logger.info("CHIRPS district daily parquet already exists at %s; skipping.", out_parquet)
        return out_parquet

    if start_year is None:
        start_year = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    if end_year is None:
        end_year = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"]) + 1

    years = list(range(start_year, end_year + 1))
    nc_paths = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                _download_chirps_year,
                yr,
                raw_dir,
                chirps_cfg["iri_template"],
                chirps_cfg["chc_p25_template"],
                bbox,
                False,
            ): yr
            for yr in years
        }
        for fut in as_completed(futs):
            yr = futs[fut]
            nc_paths[yr] = fut.result()

    gdf = gpd.read_file(boundaries_path).to_crs(epsg=4326)
    idx_to_name = dict(zip(gdf["district_idx"], gdf["district_std"]))

    all_frames: List[pd.DataFrame] = []
    cached_grid_key = None
    label_grid = None

    for yr in years:
        ds = xr.open_dataset(nc_paths[yr])
        var_name = "prcp" if "prcp" in ds.data_vars else ("precip" if "precip" in ds.data_vars else list(ds.data_vars)[0])
        lon_name = "X" if "X" in ds.coords else ("longitude" if "longitude" in ds.coords else "lon")
        lat_name = "Y" if "Y" in ds.coords else ("latitude" if "latitude" in ds.coords else "lat")
        time_name = "T" if "T" in ds.coords else "time"

        lons = ds[lon_name].values
        lats = ds[lat_name].values
        grid_key = (len(lons), len(lats), float(lons[0]), float(lats[0]))
        if grid_key != cached_grid_key:
            label_grid = _build_district_label_grid(gdf, lons, lats)
            cached_grid_key = grid_key

        arr = ds[var_name].values
        times = pd.to_datetime(ds[time_name].values)
        ds.close()

        arr = np.where((arr < 0) | (~np.isfinite(arr)), np.nan, arr)
        year_records = []
        for d_idx, d_name in idx_to_name.items():
            d_mask = label_grid == d_idx
            if not np.any(d_mask):
                continue
            vals = arr[:, d_mask]
            with np.errstate(invalid="ignore"):
                mean_rain = np.nanmean(vals, axis=1)
                max_rain = np.nanmax(vals, axis=1)
                valid_frac = np.mean(np.isfinite(vals), axis=1)
            year_records.append(
                pd.DataFrame(
                    {
                        "date": times,
                        "district_std": d_name,
                        "chirps_rain_mm": mean_rain.astype(np.float32),
                        "chirps_rain_pixel_max_mm": max_rain.astype(np.float32),
                        "chirps_valid_frac": valid_frac.astype(np.float32),
                    }
                )
            )
        all_frames.append(pd.concat(year_records, ignore_index=True))

    df_out = pd.concat(all_frames, ignore_index=True).sort_values(["district_std", "date"]).reset_index(drop=True)
    df_out.to_parquet(out_parquet, index=False)
    logger.info("Saved CHIRPS district daily dataset (%d rows) to %s", len(df_out), out_parquet)
    return out_parquet


if __name__ == "__main__":
    acquire_and_aggregate_chirps()

"""MODIS MOD13Q1, MOD11A2, and ESA WorldCover 2021 acquisition for Karnataka via Planetary Computer."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")

logger = get_logger(__name__)

# Precomputed bit-population lookup for uint8 clear-sky 8-day bitmask
_BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)


def decode_mod13q1_quality(vi_quality: np.ndarray, pixel_reliability: np.ndarray) -> np.ndarray:
    """Return boolean mask of valid MOD13Q1 pixels using MODLAND QA bits 0-1 and Pixel Reliability."""
    modland_qa = vi_quality.astype(np.int32) & 0b11
    return (modland_qa <= 1) & np.isin(pixel_reliability, [0, 1])


def decode_mod11a2_quality(qc_arr: np.ndarray) -> np.ndarray:
    """Return boolean mask of valid MOD11A2 pixels where Mandatory QA bits 0-1 <= 1."""
    mandatory_qa = qc_arr.astype(np.int32) & 0b11
    return mandatory_qa <= 1


def decode_mod11a2_clear_sky_count(bitmask_arr: np.ndarray) -> np.ndarray:
    """Decode 8-bit Clear_sky_days/nights bitmask into count of clear days (0..8)."""
    return _BITCOUNT_LUT[np.bitwise_and(bitmask_arr.astype(np.uint8), 0xFF)]


def _build_reference_grid(
    catalog: pystac_client.Client,
    bbox: Dict[str, float],
    boundaries_path: Path,
) -> Tuple[rasterio.CRS, rasterio.Affine, Tuple[int, int], Window, np.ndarray, Dict[int, str]]:
    """Use a MOD11A2 1km item to establish the canonical Karnataka Sinusoidal 840x822 grid & district raster."""
    items = list(
        catalog.search(
            collections=["modis-11A2-061"],
            bbox=[bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]],
            datetime="2020-07-01/2020-07-15",
        ).items()
    )
    ref_item = next(it for it in items if it.id.startswith("MOD11A2"))
    with rasterio.open(ref_item.assets["LST_Day_1km"].href) as src:
        ref_crs = src.crs
        b_sin = transform_bounds("EPSG:4326", ref_crs, bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"])
        win = from_bounds(*b_sin, transform=src.transform).round_offsets().round_lengths()
        out_shape = (int(win.height), int(win.width))
        win_transform = src.window_transform(win)

    gdf = gpd.read_file(boundaries_path).to_crs(ref_crs)
    shapes = [(geom, idx) for geom, idx in zip(gdf.geometry, gdf["district_idx"])]
    district_grid = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=win_transform,
        fill=0,
        all_touched=False,
        dtype="int32",
    )
    idx_to_name = dict(zip(gdf["district_idx"], gdf["district_std"]))
    return ref_crs, win_transform, out_shape, win, district_grid, idx_to_name


def acquire_worldcover_cropland_mask(
    catalog: pystac_client.Client,
    bbox: Dict[str, float],
    ref_crs: rasterio.CRS,
    win_transform: rasterio.Affine,
    out_shape: Tuple[int, int],
    district_grid: np.ndarray,
    idx_to_name: Dict[int, str],
    out_parquet: Path,
    mask_npy: Path,
) -> np.ndarray:
    """Compute ESA WorldCover 2021 cropland fraction (class=40) on the Karnataka MODIS 1km grid."""
    if mask_npy.exists() and out_parquet.exists():
        return np.load(mask_npy)

    logger.info("Computing ESA WorldCover 2021 cropland fraction on Karnataka 1km MODIS grid...")
    items = list(
        catalog.search(
            collections=["esa-worldcover"],
            bbox=[bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]],
        ).items()
    )
    items_2021 = [it for it in items if "2021" in it.id]
    if not items_2021:
        items_2021 = items

    cropland_frac = np.zeros(out_shape, dtype=np.float32)
    weight_sum = np.zeros(out_shape, dtype=np.float32)

    for it in items_2021:
        href = it.assets["map"].href
        with rasterio.open(href) as src:
            tile_b = transform_bounds("EPSG:4326", ref_crs, *src.bounds)
            # Reproject binary cropland indicator (class==40) to 1km grid using average resampling
            b_ll = transform_bounds(ref_crs, "EPSG:4326", *rasterio.transform.array_bounds(*out_shape, win_transform))
            inter_west = max(src.bounds.left, b_ll[0])
            inter_south = max(src.bounds.bottom, b_ll[1])
            inter_east = min(src.bounds.right, b_ll[2])
            inter_north = min(src.bounds.top, b_ll[3])
            if inter_west >= inter_east or inter_south >= inter_north:
                continue
            w = from_bounds(inter_west, inter_south, inter_east, inter_north, transform=src.transform)
            # Read at ~100m (10x downsample) so cropland fraction per ~1km MODIS cell is fast and accurate
            dst_h = max(1, int(w.height // 10))
            dst_w = max(1, int(w.width // 10))
            arr = src.read(1, window=w, out_shape=(dst_h, dst_w), resampling=Resampling.nearest)
            is_crop = (arr == 40).astype(np.float32)
            src_win_tf = rasterio.transform.from_bounds(inter_west, inter_south, inter_east, inter_north, dst_w, dst_h)

            tmp_crop = np.full(out_shape, np.nan, dtype=np.float32)
            reproject(
                source=is_crop,
                destination=tmp_crop,
                src_transform=src_win_tf,
                src_crs=src.crs,
                dst_transform=win_transform,
                dst_crs=ref_crs,
                resampling=Resampling.average,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
            valid = np.isfinite(tmp_crop)
            cropland_frac[valid] += tmp_crop[valid]
            weight_sum[valid] += 1.0

    cropland_frac = np.where(weight_sum > 0, cropland_frac / np.maximum(weight_sum, 1.0), 0.0)
    mask_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(mask_npy, cropland_frac)

    rows = []
    for d_idx, d_name in idx_to_name.items():
        m = district_grid == d_idx
        if not np.any(m):
            continue
        rows.append(
            {
                "district_std": d_name,
                "worldcover_cropland_frac": float(np.mean(cropland_frac[m])),
                "n_grid_pixels_1km": int(np.sum(m)),
                "n_cropland_pixels_ge25pct": int(np.sum(cropland_frac[m] >= 0.25)),
            }
        )
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_parquet, index=False)
    logger.info("Saved WorldCover 2021 cropland mask and district fractions to %s", out_parquet)
    return cropland_frac


def _parse_item_date(item) -> pd.Timestamp:
    """Extract composite start date from STAC item properties or MODIS granule ID (AYYYYDDD)."""
    if item.datetime is not None:
        return pd.Timestamp(item.datetime).tz_localize(None).normalize()
    dt_str = item.properties.get("start_datetime") or item.properties.get("datetime")
    if dt_str:
        return pd.Timestamp(dt_str).tz_localize(None).normalize()
    # Fallback: parse AYYYYDDD from ID e.g. MOD13Q1.A2020209.h25v07.061...
    for part in str(item.id).split("."):
        if len(part) == 8 and part.startswith("A") and part[1:].isdigit():
            return pd.to_datetime(part[1:], format="%Y%j")
    raise ValueError(f"Cannot determine acquisition date for STAC item: {item.id}")


def _process_mod13q1_item(
    item,
    win_1km: Window,
    out_shape: Tuple[int, int],
    district_grid: np.ndarray,
    cropland_mask: np.ndarray,
    idx_to_name: Dict[int, str],
) -> List[dict]:
    acq_date = _parse_item_date(item)
    win = Window(
        win_1km.col_off * 4,
        win_1km.row_off * 4,
        win_1km.width * 4,
        win_1km.height * 4,
    )
    with rasterio.open(item.assets["250m_16_days_NDVI"].href) as s_ndvi:
        ndvi_raw = s_ndvi.read(1, window=win, out_shape=out_shape, boundless=True, fill_value=-3000, resampling=Resampling.nearest).astype(np.float32)

    with rasterio.open(item.assets["250m_16_days_EVI"].href) as s_evi:
        evi_raw = s_evi.read(1, window=win, out_shape=out_shape, boundless=True, fill_value=-3000, resampling=Resampling.nearest).astype(np.float32)

    with rasterio.open(item.assets["250m_16_days_VI_Quality"].href) as s_qc:
        vi_qc = s_qc.read(1, window=win, out_shape=out_shape, boundless=True, fill_value=65535, resampling=Resampling.nearest)

    with rasterio.open(item.assets["250m_16_days_pixel_reliability"].href) as s_rel:
        pix_rel = s_rel.read(1, window=win, out_shape=out_shape, boundless=True, fill_value=-1, resampling=Resampling.nearest)

    qc_ok = decode_mod13q1_quality(vi_qc, pix_rel)
    ndvi_ok = qc_ok & (ndvi_raw >= -2000) & (ndvi_raw <= 10000)
    evi_ok = qc_ok & (evi_raw >= -2000) & (evi_raw <= 10000)

    ndvi = np.where(ndvi_ok, ndvi_raw * 0.0001, np.nan)
    evi = np.where(evi_ok, evi_raw * 0.0001, np.nan)
    crop_pix = cropland_mask >= 0.25

    rows = []
    for d_idx, d_name in idx_to_name.items():
        dm = district_grid == d_idx
        if not np.any(dm):
            continue
        nv = ndvi[dm]
        ev = evi[dm]
        valid_n = np.isfinite(nv)
        cm = dm & crop_pix
        nv_c = ndvi[cm] if np.any(cm) else nv
        ev_c = evi[cm] if np.any(cm) else ev

        rows.append(
            {
                "date": acq_date,
                "district_std": d_name,
                "ndvi_mean": float(np.nanmean(nv)) if np.any(valid_n) else np.nan,
                "ndvi_std": float(np.nanstd(nv)) if np.any(valid_n) else np.nan,
                "ndvi_max": float(np.nanmax(nv)) if np.any(valid_n) else np.nan,
                "ndvi_min": float(np.nanmin(nv)) if np.any(valid_n) else np.nan,
                "evi_mean": float(np.nanmean(ev)) if np.any(np.isfinite(ev)) else np.nan,
                "ndvi_cropland_mean": float(np.nanmean(nv_c)) if np.any(np.isfinite(nv_c)) else np.nan,
                "evi_cropland_mean": float(np.nanmean(ev_c)) if np.any(np.isfinite(ev_c)) else np.nan,
                "mod13_valid_frac": float(np.mean(valid_n)),
            }
        )
    return rows


def _process_mod11a2_item(
    item,
    win: Window,
    out_shape_2km: Tuple[int, int],
    district_grid_2km: np.ndarray,
    cropland_mask_2km: np.ndarray,
    idx_to_name: Dict[int, str],
) -> List[dict]:
    acq_date = _parse_item_date(item)
    with rasterio.open(item.assets["LST_Day_1km"].href) as s_day:
        lst_d_raw = s_day.read(1, window=win, out_shape=out_shape_2km, resampling=Resampling.nearest).astype(np.float32)
    with rasterio.open(item.assets["QC_Day"].href) as s_qcd:
        qc_d = s_qcd.read(1, window=win, out_shape=out_shape_2km, resampling=Resampling.nearest)
    with rasterio.open(item.assets["LST_Night_1km"].href) as s_night:
        lst_n_raw = s_night.read(1, window=win, out_shape=out_shape_2km, resampling=Resampling.nearest).astype(np.float32)
    with rasterio.open(item.assets["QC_Night"].href) as s_qcn:
        qc_n = s_qcn.read(1, window=win, out_shape=out_shape_2km, resampling=Resampling.nearest)
    with rasterio.open(item.assets["Clear_sky_days"].href) as s_csd:
        csd = decode_mod11a2_clear_sky_count(s_csd.read(1, window=win, out_shape=out_shape_2km, resampling=Resampling.nearest))

    ok_d = decode_mod11a2_quality(qc_d) & (lst_d_raw >= 7500) & (lst_d_raw <= 65535)
    ok_n = decode_mod11a2_quality(qc_n) & (lst_n_raw >= 7500) & (lst_n_raw <= 65535)

    lst_d_c = np.where(ok_d, lst_d_raw * 0.02 - 273.15, np.nan)
    lst_n_c = np.where(ok_n, lst_n_raw * 0.02 - 273.15, np.nan)
    crop_pix = cropland_mask_2km >= 0.25

    rows = []
    for d_idx, d_name in idx_to_name.items():
        dm = district_grid_2km == d_idx
        if not np.any(dm):
            continue
        ld = lst_d_c[dm]
        ln = lst_n_c[dm]
        cm = dm & crop_pix
        ld_c = lst_d_c[cm] if np.any(cm) else ld
        rows.append(
            {
                "date": acq_date,
                "district_std": d_name,
                "lst_day_c": float(np.nanmean(ld)) if np.any(np.isfinite(ld)) else np.nan,
                "lst_night_c": float(np.nanmean(ln)) if np.any(np.isfinite(ln)) else np.nan,
                "lst_day_cropland_c": float(np.nanmean(ld_c)) if np.any(np.isfinite(ld_c)) else np.nan,
                "clear_sky_days_mean": float(np.mean(csd[dm])),
                "mod11_day_valid_frac": float(np.mean(np.isfinite(ld))),
                "mod11_night_valid_frac": float(np.mean(np.isfinite(ln))),
            }
        )
    return rows


def acquire_modis_and_worldcover(
    start_year: int | None = None,
    end_year: int | None = None,
    max_workers: int = 8,
    force: bool = False,
) -> Tuple[Path, Path, Path]:
    """Acquire MODIS MOD13Q1, MOD11A2, and WorldCover 2021 district series for Karnataka."""
    cfg = load_all_configs()
    ds_cfg = cfg["dataset"]["datasets"]
    bbox = cfg["settings"]["study_bbox_epsg4326"]
    boundaries_path = resolve_path(ds_cfg["boundaries"]["raw_geojson"])

    out_13 = resolve_path(ds_cfg["modis_mod13q1"]["output_parquet"])
    out_11 = resolve_path(ds_cfg["modis_mod11a2"]["output_parquet"])
    out_wc = resolve_path(ds_cfg["worldcover"]["output_parquet"])
    raw_13_dir = resolve_path(cfg["settings"]["paths"]["raw_dir"]) / "modis_mod13q1"
    raw_11_dir = resolve_path(cfg["settings"]["paths"]["raw_dir"]) / "modis_mod11a2"
    mask_npy = resolve_path(cfg["settings"]["paths"]["raw_dir"]) / "worldcover" / "karnataka_cropland_1km.npy"
    raw_13_dir.mkdir(parents=True, exist_ok=True)
    raw_11_dir.mkdir(parents=True, exist_ok=True)

    if out_13.exists() and out_11.exists() and out_wc.exists() and not force:
        logger.info("MODIS and WorldCover interim parquets already exist; skipping.")
        return out_13, out_11, out_wc

    if start_year is None:
        start_year = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    if end_year is None:
        end_year = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"]) + 1

    catalog = pystac_client.Client.open(
        ds_cfg["modis_mod13q1"]["stac_api"],
        modifier=planetary_computer.sign_inplace,
    )
    ref_crs, win_transform, out_shape, win, district_grid, idx_to_name = _build_reference_grid(
        catalog, bbox, boundaries_path
    )
    cropland_mask = acquire_worldcover_cropland_mask(
        catalog, bbox, ref_crs, win_transform, out_shape, district_grid, idx_to_name, out_wc, mask_npy
    )

    # 1. MOD13Q1 year by year with checkpointing
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_HTTP_MAX_RETRY="1",
        GDAL_HTTP_RETRY_DELAY="1",
        GDAL_HTTP_TIMEOUT="20",
    ):
        if not out_13.exists() or force:
            all_13 = []
            for yr in range(start_year, end_year + 1):
                yr_pq = raw_13_dir / f"mod13q1_{yr}.parquet"
                if yr_pq.exists() and not force:
                    all_13.append(pd.read_parquet(yr_pq))
                    continue
                cat_yr = pystac_client.Client.open(ds_cfg["modis_mod13q1"]["stac_api"], modifier=planetary_computer.sign_inplace)
                items = [
                    it
                    for it in cat_yr.search(
                        collections=[ds_cfg["modis_mod13q1"]["collection"]],
                        bbox=[bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]],
                        datetime=f"{yr}-01-01/{yr}-12-31",
                    ).items()
                    if it.id.startswith("MOD13Q1") and ".h25v07." in it.id
                ]
                yr_rows: List[dict] = []
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = {
                        pool.submit(
                            _process_mod13q1_item, it, win, out_shape, district_grid, cropland_mask, idx_to_name
                        ): it.id
                        for it in items
                    }
                    for fut in as_completed(futs):
                        try:
                            yr_rows.extend(fut.result())
                        except Exception as exc:
                            logger.warning("MOD13Q1 item %s failed (%s); skipping scene.", futs[fut], exc)
                if not yr_rows:
                    raise RuntimeError(f"MOD13Q1 year {yr} yielded 0 scenes; check network connectivity.")
                df_yr = pd.DataFrame(yr_rows).sort_values(["district_std", "date"])
                df_yr.to_parquet(yr_pq, index=False)
                all_13.append(df_yr)
                logger.info("MOD13Q1 year %d complete: %d scenes -> %d rows.", yr, len(items), len(df_yr))
            pd.concat(all_13, ignore_index=True).sort_values(["district_std", "date"]).to_parquet(out_13, index=False)

        # 2. MOD11A2 year by year with checkpointing (using 2x COG overview ~1.85 km for fast zonal extraction)
        out_shape_2km = (out_shape[0] // 2, out_shape[1] // 2)
        district_grid_2km = district_grid[::2, ::2][: out_shape_2km[0], : out_shape_2km[1]]
        cropland_mask_2km = cropland_mask[::2, ::2][: out_shape_2km[0], : out_shape_2km[1]]
        if not out_11.exists() or force:
            all_11 = []
            for yr in range(start_year, end_year + 1):
                yr_pq = raw_11_dir / f"mod11a2_{yr}.parquet"
                if yr_pq.exists() and not force:
                    all_11.append(pd.read_parquet(yr_pq))
                    continue
                cat_yr = pystac_client.Client.open(ds_cfg["modis_mod11a2"]["stac_api"], modifier=planetary_computer.sign_inplace)
                items = [
                    it
                    for it in cat_yr.search(
                        collections=[ds_cfg["modis_mod11a2"]["collection"]],
                        bbox=[bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]],
                        datetime=f"{yr}-01-01/{yr}-12-31",
                    ).items()
                    if it.id.startswith("MOD11A2") and ".h25v07." in it.id
                ]
                yr_rows = []
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = {
                        pool.submit(_process_mod11a2_item, it, win, out_shape_2km, district_grid_2km, cropland_mask_2km, idx_to_name): it.id
                        for it in items
                    }
                    for fut in as_completed(futs):
                        try:
                            yr_rows.extend(fut.result())
                        except Exception as exc:
                            logger.warning("MOD11A2 item %s failed (%s); skipping scene.", futs[fut], exc)
                if not yr_rows:
                    raise RuntimeError(f"MOD11A2 year {yr} yielded 0 scenes; check network connectivity.")
                df_yr = pd.DataFrame(yr_rows).sort_values(["district_std", "date"])
                df_yr.to_parquet(yr_pq, index=False)
                all_11.append(df_yr)
                logger.info("MOD11A2 year %d complete: %d scenes -> %d rows.", yr, len(items), len(df_yr))
            pd.concat(all_11, ignore_index=True).sort_values(["district_std", "date"]).to_parquet(out_11, index=False)

    logger.info("MODIS acquisition complete: %s, %s", out_13, out_11)
    return out_13, out_11, out_wc


if __name__ == "__main__":
    acquire_modis_and_worldcover()

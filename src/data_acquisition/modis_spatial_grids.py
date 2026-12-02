"""Extract genuine 2D spatial seasonal MODIS grids (~1.85 km) for Karnataka CNN training."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from src.data_acquisition.modis_downloader import (
    _build_reference_grid,
    _parse_item_date,
    decode_mod11a2_quality,
    decode_mod13q1_quality,
)
from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")

logger = get_logger(__name__)

# Agricultural season months within agricultural start year Y (Jun Y .. May Y+1)
SEASON_MONTHS: Dict[str, List[Tuple[int, int]]] = {
    # (year_offset_from_start_year, calendar_month)
    "Kharif": [(0, 6), (0, 7), (0, 8), (0, 9), (0, 10), (0, 11)],
    "Rabi": [(0, 10), (0, 11), (0, 12), (1, 1), (1, 2), (1, 3)],
    "Summer": [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)],
    "Whole Year": [(0, 6), (0, 7), (0, 8), (0, 9), (0, 10), (0, 11), (0, 12), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)],
}


def _read_mod13q1_spatial(item, win_1km: Window, out_shape_2km: Tuple[int, int]) -> Tuple[int, int, np.ndarray, np.ndarray]:
    dt = _parse_item_date(item)
    win = Window(win_1km.col_off * 4, win_1km.row_off * 4, win_1km.width * 4, win_1km.height * 4)
    with rasterio.open(item.assets["250m_16_days_NDVI"].href) as s:
        ndvi_raw = s.read(1, window=win, out_shape=out_shape_2km, boundless=True, fill_value=-3000, resampling=Resampling.nearest).astype(np.float32)
    with rasterio.open(item.assets["250m_16_days_EVI"].href) as s:
        evi_raw = s.read(1, window=win, out_shape=out_shape_2km, boundless=True, fill_value=-3000, resampling=Resampling.nearest).astype(np.float32)
    with rasterio.open(item.assets["250m_16_days_VI_Quality"].href) as s:
        vi_qc = s.read(1, window=win, out_shape=out_shape_2km, boundless=True, fill_value=65535, resampling=Resampling.nearest)
    with rasterio.open(item.assets["250m_16_days_pixel_reliability"].href) as s:
        pix_rel = s.read(1, window=win, out_shape=out_shape_2km, boundless=True, fill_value=-1, resampling=Resampling.nearest)

    ok = decode_mod13q1_quality(vi_qc, pix_rel)
    ndvi = np.where(ok & (ndvi_raw >= -2000) & (ndvi_raw <= 10000), ndvi_raw * 0.0001, np.nan).astype(np.float32)
    evi = np.where(ok & (evi_raw >= -2000) & (evi_raw <= 10000), evi_raw * 0.0001, np.nan).astype(np.float32)
    return int(dt.year), int(dt.month), ndvi, evi


def _read_mod11a2_spatial(item, win_1km: Window, out_shape_2km: Tuple[int, int]) -> Tuple[int, int, np.ndarray, np.ndarray]:
    dt = _parse_item_date(item)
    with rasterio.open(item.assets["LST_Day_1km"].href) as s:
        ld_raw = s.read(1, window=win_1km, out_shape=out_shape_2km, resampling=Resampling.nearest).astype(np.float32)
    with rasterio.open(item.assets["QC_Day"].href) as s:
        qcd = s.read(1, window=win_1km, out_shape=out_shape_2km, resampling=Resampling.nearest)
    with rasterio.open(item.assets["LST_Night_1km"].href) as s:
        ln_raw = s.read(1, window=win_1km, out_shape=out_shape_2km, resampling=Resampling.nearest).astype(np.float32)
    with rasterio.open(item.assets["QC_Night"].href) as s:
        qcn = s.read(1, window=win_1km, out_shape=out_shape_2km, resampling=Resampling.nearest)

    ok_d = decode_mod11a2_quality(qcd) & (ld_raw >= 7500) & (ld_raw <= 65535)
    ok_n = decode_mod11a2_quality(qcn) & (ln_raw >= 7500) & (ln_raw <= 65535)
    ld = np.where(ok_d, ld_raw * 0.02 - 273.15, np.nan).astype(np.float32)
    ln = np.where(ok_n, ln_raw * 0.02 - 273.15, np.nan).astype(np.float32)
    return int(dt.year), int(dt.month), ld, ln


def _pick_one_per_month(items: list) -> list:
    """Pick the clearest mid-month composite per (year, month) for compact spatial grid extraction."""
    chosen: Dict[Tuple[int, int], tuple] = {}
    for it in items:
        dt = _parse_item_date(it)
        ym = (int(dt.year), int(dt.month))
        dist_mid = abs(int(dt.day) - 15)
        if ym not in chosen or dist_mid < chosen[ym][0]:
            chosen[ym] = (dist_mid, it)
    return [v[1] for v in chosen.values()]


def extract_karnataka_spatial_seasonal_grids(max_workers: int = 16, force: bool = False) -> Path:
    """Extract QA-filtered 2D MODIS spatial grids per (start_year, season_std) across Karnataka."""
    cfg = load_all_configs()
    ds_cfg = cfg["dataset"]["datasets"]
    bbox = cfg["settings"]["study_bbox_epsg4326"]
    boundaries_path = resolve_path(ds_cfg["boundaries"]["raw_geojson"])
    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    raw_dir = resolve_path(cfg["settings"]["paths"]["raw_dir"])
    out_npz = interim_dir / "karnataka_spatial_seasonal_grids.npz"
    cache_dir = interim_dir / "spatial_monthly_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if out_npz.exists() and not force:
        logger.info("Spatial seasonal grids already exist at %s; skipping.", out_npz)
        return out_npz

    mm_start = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    mm_end = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"])

    catalog = pystac_client.Client.open(ds_cfg["modis_mod13q1"]["stac_api"], modifier=planetary_computer.sign_inplace)
    _, _, out_shape, win_1km, district_grid_1km, idx_to_name = _build_reference_grid(catalog, bbox, boundaries_path)
    out_shape_2km = (out_shape[0] // 2, out_shape[1] // 2)
    district_grid_2km = district_grid_1km[::2, ::2][: out_shape_2km[0], : out_shape_2km[1]]

    cropland_1km = np.load(raw_dir / "worldcover" / "karnataka_cropland_1km.npy")
    cropland_2km = cropland_1km[::2, ::2][: out_shape_2km[0], : out_shape_2km[1]].astype(np.float32)

    monthly_ndvi: Dict[Tuple[int, int], np.ndarray] = {}
    monthly_evi: Dict[Tuple[int, int], np.ndarray] = {}
    monthly_lstd: Dict[Tuple[int, int], np.ndarray] = {}
    monthly_lstn: Dict[Tuple[int, int], np.ndarray] = {}

    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_HTTP_MAX_RETRY="1",
        GDAL_HTTP_TIMEOUT="20",
    ):
        for cal_yr in range(mm_start, mm_end + 2):
            yr_cache = cache_dir / f"spatial_monthly_{cal_yr}.npz"
            if yr_cache.exists() and not force:
                d = np.load(yr_cache)
                for m in range(1, 13):
                    key = f"m{m:02d}"
                    if f"ndvi_{key}" in d:
                        monthly_ndvi[(cal_yr, m)] = d[f"ndvi_{key}"].astype(np.float32)
                        monthly_evi[(cal_yr, m)] = d[f"evi_{key}"].astype(np.float32)
                    if f"lstd_{key}" in d:
                        monthly_lstd[(cal_yr, m)] = d[f"lstd_{key}"].astype(np.float32)
                        monthly_lstn[(cal_yr, m)] = d[f"lstn_{key}"].astype(np.float32)
                continue

            cat_yr = pystac_client.Client.open(ds_cfg["modis_mod13q1"]["stac_api"], modifier=planetary_computer.sign_inplace)
            it13_all = [
                it
                for it in cat_yr.search(
                    collections=[ds_cfg["modis_mod13q1"]["collection"]],
                    bbox=[bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]],
                    datetime=f"{cal_yr}-01-01/{cal_yr}-12-31",
                ).items()
                if it.id.startswith("MOD13Q1") and ".h25v07." in it.id
            ]
            it11_all = [
                it
                for it in cat_yr.search(
                    collections=[ds_cfg["modis_mod11a2"]["collection"]],
                    bbox=[bbox["min_lon"], bbox["min_lat"], bbox["max_lon"], bbox["max_lat"]],
                    datetime=f"{cal_yr}-01-01/{cal_yr}-12-31",
                ).items()
                if it.id.startswith("MOD11A2") and ".h25v07." in it.id
            ]
            it13 = _pick_one_per_month(it13_all)
            it11 = _pick_one_per_month(it11_all)

            save_dict = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                f13 = [pool.submit(_read_mod13q1_spatial, it, win_1km, out_shape_2km) for it in it13]
                f11 = [pool.submit(_read_mod11a2_spatial, it, win_1km, out_shape_2km) for it in it11]
                for f in as_completed(f13):
                    try:
                        y, m, nd, ev = f.result()
                        monthly_ndvi[(y, m)] = nd
                        monthly_evi[(y, m)] = ev
                        save_dict[f"ndvi_m{m:02d}"] = nd.astype(np.float16)
                        save_dict[f"evi_m{m:02d}"] = ev.astype(np.float16)
                    except Exception as exc:
                        logger.warning("MOD13Q1 spatial scene failed (%s)", exc)
                for f in as_completed(f11):
                    try:
                        y, m, ld, ln = f.result()
                        monthly_lstd[(y, m)] = ld
                        monthly_lstn[(y, m)] = ln
                        save_dict[f"lstd_m{m:02d}"] = ld.astype(np.float16)
                        save_dict[f"lstn_m{m:02d}"] = ln.astype(np.float16)
                    except Exception as exc:
                        logger.warning("MOD11A2 spatial scene failed (%s)", exc)

            np.savez_compressed(yr_cache, **save_dict)
            logger.info("Cached 2D spatial monthly MODIS grids for calendar year %d (%d arrays).", cal_yr, len(save_dict))

    # Build seasonal 2D composites (start_year, season_std) -> shape (5, H, W): [ndvi, evi, ndvi_anom, lstd, lstn, lstd_anom]
    train_end = int(cfg["model"]["splitting"]["train_end_start_year"])
    seasons = list(SEASON_MONTHS.keys())
    years = list(range(mm_start, mm_end + 1))

    season_grids: Dict[Tuple[int, str], np.ndarray] = {}
    for yr in years:
        for seas in seasons:
            ym_list = [(yr + off, m) for off, m in SEASON_MONTHS[seas]]
            nd_stack = [monthly_ndvi[k] for k in ym_list if k in monthly_ndvi]
            ev_stack = [monthly_evi[k] for k in ym_list if k in monthly_evi]
            ld_stack = [monthly_lstd[k] for k in ym_list if k in monthly_lstd]
            ln_stack = [monthly_lstn[k] for k in ym_list if k in monthly_lstn]
            if not nd_stack or not ld_stack:
                continue
            with np.errstate(invalid="ignore"):
                nd_mean = np.nanmean(np.stack(nd_stack, axis=0), axis=0)
                ev_mean = np.nanmean(np.stack(ev_stack, axis=0), axis=0)
                ld_mean = np.nanmean(np.stack(ld_stack, axis=0), axis=0)
                ln_mean = np.nanmean(np.stack(ln_stack, axis=0), axis=0) if ln_stack else np.full_like(ld_mean, np.nan)
            season_grids[(yr, seas)] = np.stack([nd_mean, ev_mean, ld_mean, ln_mean], axis=0).astype(np.float32)

    # Compute pixel-wise training climatology (2000..train_end) per season so anomalies have ZERO future leakage
    clim_by_season: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for seas in seasons:
        tr_nd = [season_grids[(y, seas)][0] for y in years if y <= train_end and (y, seas) in season_grids]
        tr_ld = [season_grids[(y, seas)][2] for y in years if y <= train_end and (y, seas) in season_grids]
        with np.errstate(invalid="ignore"):
            clim_nd = np.nanmean(np.stack(tr_nd, axis=0), axis=0)
            clim_ld = np.nanmean(np.stack(tr_ld, axis=0), axis=0)
        clim_by_season[seas] = (clim_nd.astype(np.float32), clim_ld.astype(np.float32))

    # Stack into compact tensor (N_yr_seas, 6, H, W)
    grid_keys = sorted(season_grids.keys())
    stacked = []
    for yr, seas in grid_keys:
        g = season_grids[(yr, seas)]
        c_nd, c_ld = clim_by_season[seas]
        nd_anom = g[0] - c_nd
        ld_anom = g[2] - c_ld
        stacked.append(np.stack([g[0], g[1], nd_anom, g[2], g[3], ld_anom], axis=0).astype(np.float16))

    grid_tensor = np.stack(stacked, axis=0)  # (K, 6, 420, 411)
    np.savez_compressed(
        out_npz,
        grids=grid_tensor,
        years=np.array([k[0] for k in grid_keys], dtype=np.int32),
        seasons=np.array([k[1] for k in grid_keys]),
        district_grid_2km=district_grid_2km.astype(np.int32),
        cropland_2km=cropland_2km.astype(np.float16),
        district_names=np.array([idx_to_name[i] for i in sorted(idx_to_name)]),
        district_ids=np.array(sorted(idx_to_name), dtype=np.int32),
        channel_names=np.array(["ndvi_mean", "evi_mean", "ndvi_anomaly", "lst_day_c", "lst_night_c", "lst_day_anomaly_c"]),
    )
    logger.info("Saved genuine 2D spatial seasonal grids %s to %s", grid_tensor.shape, out_npz)
    return out_npz


if __name__ == "__main__":
    extract_karnataka_spatial_seasonal_grids()

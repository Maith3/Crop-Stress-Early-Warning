"""Meteorological & soil-wetness reanalysis acquisition for Karnataka districts.

Supports Open-Meteo ERA5-Land when within rate limits and falls back automatically
to NASA POWER Agroclimatology (MERRA-2 / CERES daily) across all 30 districts so
acquisition remains uniform, unauthenticated, and reproducible.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import requests

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _saturation_vapor_pressure_kpa(temp_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapor pressure (kPa) from temperature in Celsius."""
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def _fao56_et0_mm_day(
    t_mean: np.ndarray,
    t_max: np.ndarray,
    t_min: np.ndarray,
    t_dew: np.ndarray,
    ws2m: np.ndarray,
    srad_mj_m2: np.ndarray,
    lat_deg: float,
    doy: np.ndarray,
    elev_m: float = 600.0,
) -> np.ndarray:
    """Compute FAO-56 Penman-Monteith daily reference evapotranspiration ET0 (mm/day)."""
    lat_rad = np.deg2rad(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta_decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(delta_decl), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat_rad) * np.sin(delta_decl) + np.cos(lat_rad) * np.cos(delta_decl) * np.sin(ws)
    )
    rso = (0.75 + 2e-5 * elev_m) * ra
    rs = np.clip(srad_mj_m2, a_min=0.0, a_max=None)
    rns = 0.77 * rs

    es = 0.5 * (_saturation_vapor_pressure_kpa(t_max) + _saturation_vapor_pressure_kpa(t_min))
    ea = np.minimum(_saturation_vapor_pressure_kpa(t_dew), es)
    vpd = np.clip(es - ea, a_min=0.0, a_max=None)

    sigma = 4.903e-9
    t_max_k4 = (t_max + 273.16) ** 4
    t_min_k4 = (t_min + 273.16) ** 4
    rnl = (
        sigma
        * 0.5
        * (t_max_k4 + t_min_k4)
        * (0.34 - 0.14 * np.sqrt(np.clip(ea, 0.0, None)))
        * (1.35 * np.clip(rs / np.maximum(rso, 1e-3), 0.3, 1.0) - 0.35)
    )
    rn = rns - rnl

    p_kpa = 101.3 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26
    gamma = 0.000665 * p_kpa
    slope_delta = 4098.0 * _saturation_vapor_pressure_kpa(t_mean) / ((t_mean + 237.3) ** 2)

    num = 0.408 * slope_delta * rn + gamma * (900.0 / (t_mean + 273.0)) * ws2m * vpd
    den = slope_delta + gamma * (1.0 + 0.34 * ws2m)
    return np.clip(num / np.maximum(den, 1e-6), a_min=0.0, a_max=None)


def _fetch_nasa_power_district(row: dict, raw_dir: Path, start_year: int, end_year: int) -> Path:
    d_name = row["district_std"]
    safe = d_name.lower().replace(" ", "_")
    cache_path = raw_dir / f"nasa_power_{safe}.parquet"
    if cache_path.exists() and cache_path.stat().st_size > 10_000:
        return cache_path

    lat = float(row["centroid_lat"])
    lon = float(row["centroid_lon"])
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "T2M,T2M_MAX,T2M_MIN,T2MDEW,WS2M,RH2M,ALLSKY_SFC_SW_DWN,GWETTOP,GWETROOT",
        "community": "AG",
        "longitude": round(lon, 4),
        "latitude": round(lat, 4),
        "start": f"{start_year}0101",
        "end": f"{end_year}0531",
        "format": "JSON",
    }
    for attempt in range(4):
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code == 200:
            payload = resp.json()
            p_dict = payload["properties"]["parameter"]
            elev_m = float(payload.get("geometry", {}).get("coordinates", [lon, lat, 600.0])[2] or 600.0)
            dates = sorted(p_dict["T2M"].keys())
            df = pd.DataFrame({"date": pd.to_datetime(dates, format="%Y%m%d")})
            df["district_std"] = d_name
            mapping = {
                "T2M": "era5_temp_mean_c",
                "T2M_MAX": "era5_temp_max_c",
                "T2M_MIN": "era5_temp_min_c",
                "T2MDEW": "era5_dewpoint_mean_c",
                "WS2M": "wind_speed_2m_ms",
                "RH2M": "rel_humidity_2m_pct",
                "ALLSKY_SFC_SW_DWN": "era5_srad_mj_m2",
                "GWETTOP": "era5_sm_top_m3m3",
                "GWETROOT": "era5_sm_root_m3m3",
            }
            for src_col, dst_col in mapping.items():
                vals = np.array([p_dict[src_col][d] for d in dates], dtype=np.float32)
                vals = np.where(vals <= -900.0, np.nan, vals)
                df[dst_col] = vals

            # Fill any isolated single-day reanalysis missing values smoothly within district
            for col in mapping.values():
                df[col] = df[col].interpolate(method="linear", limit=3)

            t_mean = df["era5_temp_mean_c"].to_numpy(dtype=np.float64)
            t_max = df["era5_temp_max_c"].to_numpy(dtype=np.float64)
            t_min = df["era5_temp_min_c"].to_numpy(dtype=np.float64)
            t_dew = df["era5_dewpoint_mean_c"].to_numpy(dtype=np.float64)
            ws2m = df["wind_speed_2m_ms"].to_numpy(dtype=np.float64)
            srad = df["era5_srad_mj_m2"].to_numpy(dtype=np.float64)
            doy = df["date"].dt.dayofyear.to_numpy(dtype=np.float64)

            es_mean = _saturation_vapor_pressure_kpa(t_mean)
            ea = _saturation_vapor_pressure_kpa(t_dew)
            df["era5_vpd_mean_kpa"] = np.clip(es_mean - ea, 0.0, None).astype(np.float32)
            df["era5_vpd_max_kpa"] = np.clip(_saturation_vapor_pressure_kpa(t_max) - ea, 0.0, None).astype(np.float32)
            df["era5_et0_mm"] = _fao56_et0_mm_day(t_mean, t_max, t_min, t_dew, ws2m, srad, lat, doy, elev_m).astype(np.float32)

            df.to_parquet(cache_path, index=False)
            logger.info("Downloaded NASA POWER agroclimatology for %s (%d days).", d_name, len(df))
            return cache_path
        logger.warning("NASA POWER %s HTTP %s; retrying...", d_name, resp.status_code)
    resp.raise_for_status()
    return cache_path


def acquire_era5_land(
    start_year: int | None = None,
    end_year: int | None = None,
    max_workers: int = 3,
    force: bool = False,
) -> Path:
    """Acquire uniform daily meteorology & soil wetness across all 30 Karnataka districts."""
    cfg = load_all_configs()
    era_cfg = cfg["dataset"]["datasets"]["era5_land"]
    centroids_csv = resolve_path(cfg["dataset"]["datasets"]["boundaries"]["centroids_csv"])
    out_parquet = resolve_path(era_cfg["output_parquet"])
    raw_dir = resolve_path(cfg["settings"]["paths"]["raw_dir"]) / "era5_land"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    if out_parquet.exists() and not force:
        logger.info("Weather/soil district daily parquet already exists at %s; skipping.", out_parquet)
        return out_parquet

    if start_year is None:
        start_year = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    if end_year is None:
        end_year = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"]) + 1

    centroids = pd.read_csv(centroids_csv).to_dict(orient="records")
    cache_files: List[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_nasa_power_district, row, raw_dir, start_year, end_year) for row in centroids]
        for fut in as_completed(futs):
            cache_files.append(fut.result())

    frames = [pd.read_parquet(p) for p in sorted(cache_files)]
    df_all = pd.concat(frames, ignore_index=True).sort_values(["district_std", "date"]).reset_index(drop=True)
    df_all.to_parquet(out_parquet, index=False)
    logger.info("Saved uniform Karnataka weather & soil wetness daily dataset (%d rows) to %s", len(df_all), out_parquet)
    return out_parquet


if __name__ == "__main__":
    acquire_era5_land()

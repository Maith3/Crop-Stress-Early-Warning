"""Preprocessing, alignment, and training-baseline climatology for satellite and weather streams."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _date_to_semi_month_step(dates: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Map calendar dates to agricultural year (Jun Y .. May Y+1) and 24 semi-monthly bins (0..23)."""
    dt = pd.to_datetime(dates)
    cal_year = dt.dt.year
    cal_month = dt.dt.month
    # Agricultural year starts in June: Jun-Dec belong to year Y, Jan-May belong to Y-1
    ag_start_year = np.where(cal_month >= 6, cal_year, cal_year - 1)
    ag_month_idx = np.where(cal_month >= 6, cal_month - 6, cal_month + 6)  # 0=Jun .. 11=May
    half_idx = np.where(dt.dt.day <= 15, 0, 1)
    semi_month_idx = ag_month_idx * 2 + half_idx  # 0..23 across the agricultural year
    return pd.Series(ag_start_year, index=dates.index, dtype="int32"), pd.Series(
        semi_month_idx, index=dates.index, dtype="int32"
    )


def preprocess_environmental_streams() -> Path:
    """Align MODIS MOD13Q1, MOD11A2, CHIRPS, and ERA5-Land onto a unified district x ag_year x semi-month panel."""
    cfg = load_all_configs()
    ds_cfg = cfg["dataset"]["datasets"]
    split_cfg = cfg["model"]["splitting"]
    train_end_year = int(split_cfg["train_end_start_year"])

    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    out_panel = interim_dir / "karnataka_env_semimonthly_panel.parquet"
    qa_json = interim_dir / "environmental_preprocessing_audit.json"

    df_chirps = pd.read_parquet(resolve_path(ds_cfg["chirps"]["output_parquet"]))
    df_era5 = pd.read_parquet(resolve_path(ds_cfg["era5_land"]["output_parquet"]))
    df_13 = pd.read_parquet(resolve_path(ds_cfg["modis_mod13q1"]["output_parquet"]))
    df_11 = pd.read_parquet(resolve_path(ds_cfg["modis_mod11a2"]["output_parquet"]))
    df_wc = pd.read_parquet(resolve_path(ds_cfg["worldcover"]["output_parquet"]))

    # 1. Standardize daily weather & rainfall together without dropping cloudy MODIS dates
    for df in (df_chirps, df_era5, df_13, df_11):
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # Daily rainfall + ERA5 merge
    daily = df_chirps.merge(df_era5, on=["district_std", "date"], how="outer")
    daily["start_year"], daily["semi_month_idx"] = _date_to_semi_month_step(daily["date"])

    # Derived daily environmental indicators
    dry_cutoff = float(ds_cfg["chirps"]["dry_day_threshold_mm"])
    daily["is_dry_day"] = (daily["chirps_rain_mm"] < dry_cutoff).astype(np.float32)
    daily["is_heat_stress_day"] = (daily["era5_temp_max_c"] >= 35.0).astype(np.float32)
    daily["era5_diurnal_temp_range_c"] = daily["era5_temp_max_c"] - daily["era5_temp_min_c"]
    daily["chirps_minus_et0_mm"] = daily["chirps_rain_mm"] - daily["era5_et0_mm"]

    daily_agg = (
        daily.groupby(["district_std", "start_year", "semi_month_idx"], as_index=False)
        .agg(
            chirps_rain_mm=("chirps_rain_mm", "sum"),
            chirps_valid_frac=("chirps_valid_frac", "mean"),
            dry_days_count=("is_dry_day", "sum"),
            heat_stress_days=("is_heat_stress_day", "sum"),
            era5_temp_mean_c=("era5_temp_mean_c", "mean"),
            era5_temp_max_c=("era5_temp_max_c", "max"),
            era5_temp_min_c=("era5_temp_min_c", "min"),
            era5_dewpoint_mean_c=("era5_dewpoint_mean_c", "mean"),
            era5_diurnal_temp_range_c=("era5_diurnal_temp_range_c", "mean"),
            era5_vpd_kpa=("era5_vpd_mean_kpa", "mean"),
            era5_vpd_max_kpa=("era5_vpd_max_kpa", "max"),
            era5_sm_top_m3m3=("era5_sm_top_m3m3", "mean"),
            era5_sm_root_m3m3=("era5_sm_root_m3m3", "mean"),
            era5_et0_mm=("era5_et0_mm", "sum"),
            era5_srad_mj=("era5_srad_mj_m2", "mean"),
            chirps_minus_et0_mm=("chirps_minus_et0_mm", "sum"),
        )
    )

    # 2. Aggregate MODIS MOD13Q1 (16-day) to semi-monthly bins preserving separate validity mask
    df_13["start_year"], df_13["semi_month_idx"] = _date_to_semi_month_step(df_13["date"])
    m13_agg = (
        df_13.groupby(["district_std", "start_year", "semi_month_idx"], as_index=False)
        .agg(
            ndvi_mean=("ndvi_mean", "mean"),
            ndvi_cropland_mean=("ndvi_cropland_mean", "mean"),
            ndvi_std=("ndvi_std", "mean"),
            ndvi_max=("ndvi_max", "max"),
            ndvi_min=("ndvi_min", "min"),
            evi_mean=("evi_mean", "mean"),
            evi_cropland_mean=("evi_cropland_mean", "mean"),
            mod13_valid_frac=("mod13_valid_frac", "mean"),
        )
    )

    # 3. Aggregate MODIS MOD11A2 (8-day) to semi-monthly bins preserving separate validity mask
    df_11["start_year"], df_11["semi_month_idx"] = _date_to_semi_month_step(df_11["date"])
    df_11["lst_diurnal_range_c"] = df_11["lst_day_c"] - df_11["lst_night_c"]
    m11_agg = (
        df_11.groupby(["district_std", "start_year", "semi_month_idx"], as_index=False)
        .agg(
            lst_day_c=("lst_day_c", "mean"),
            lst_night_c=("lst_night_c", "mean"),
            lst_day_cropland_c=("lst_day_cropland_c", "mean"),
            lst_diurnal_range_c=("lst_diurnal_range_c", "mean"),
            clear_sky_days_mean=("clear_sky_days_mean", "mean"),
            mod11_valid_frac=("mod11_day_valid_frac", "mean"),
        )
    )

    # 4. Merge streams on full (district_std, start_year, semi_month_idx) grid within multimodal window
    mm_start = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    mm_end = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"])
    panel = (
        daily_agg.merge(m13_agg, on=["district_std", "start_year", "semi_month_idx"], how="left")
        .merge(m11_agg, on=["district_std", "start_year", "semi_month_idx"], how="left")
        .merge(df_wc[["district_std", "worldcover_cropland_frac"]], on="district_std", how="left")
    )
    panel = panel[(panel["start_year"] >= mm_start) & (panel["start_year"] <= mm_end)].copy()
    panel = panel.sort_values(["district_std", "start_year", "semi_month_idx"]).reset_index(drop=True)

    # Fill isolated cloudy MODIS semi-monthly gaps ONLY within-district x within-year via short linear interpolation (limit=2)
    # after preserving the raw mod13_valid_frac and mod11_valid_frac indicators (which reflect cloudiness!).
    panel["mod13_valid_frac"] = panel["mod13_valid_frac"].fillna(0.0)
    panel["mod11_valid_frac"] = panel["mod11_valid_frac"].fillna(0.0)
    for col in ["ndvi_mean", "ndvi_cropland_mean", "ndvi_max", "ndvi_min", "ndvi_std", "evi_mean", "evi_cropland_mean"]:
        panel[col] = panel.groupby(["district_std", "start_year"])[col].transform(
            lambda s: s.interpolate(method="linear", limit=2, limit_area="inside")
        )
    for col in ["lst_day_c", "lst_night_c", "lst_day_cropland_c", "lst_diurnal_range_c"]:
        panel[col] = panel.groupby(["district_std", "start_year"])[col].transform(
            lambda s: s.interpolate(method="linear", limit=2, limit_area="inside")
        )

    # 5. Compute TRAINING-PERIOD ONLY (start_year <= train_end_year) district x semi_month climatologies
    # so validation/test anomalies & VCI have ZERO future data leakage!
    train_clim_src = panel[panel["start_year"] <= train_end_year]
    clim = (
        train_clim_src.groupby(["district_std", "semi_month_idx"], as_index=False)
        .agg(
            clim_ndvi_mean=("ndvi_mean", "mean"),
            clim_ndvi_min=("ndvi_mean", "min"),
            clim_ndvi_max=("ndvi_mean", "max"),
            clim_evi_mean=("evi_mean", "mean"),
            clim_lst_day_mean=("lst_day_c", "mean"),
            clim_rain_mean=("chirps_rain_mm", "mean"),
            clim_sm_top_mean=("era5_sm_top_m3m3", "mean"),
        )
    )
    panel = panel.merge(clim, on=["district_std", "semi_month_idx"], how="left")

    panel["ndvi_anomaly"] = panel["ndvi_mean"] - panel["clim_ndvi_mean"]
    panel["evi_anomaly"] = panel["evi_mean"] - panel["clim_evi_mean"]
    ndvi_span = (panel["clim_ndvi_max"] - panel["clim_ndvi_min"]).clip(lower=1e-3)
    panel["vci"] = ((panel["ndvi_mean"] - panel["clim_ndvi_min"]) / ndvi_span).clip(0.0, 1.5) * 100.0
    panel["lst_day_anomaly_c"] = panel["lst_day_c"] - panel["clim_lst_day_mean"]
    panel["chirps_rain_anomaly_mm"] = panel["chirps_rain_mm"] - panel["clim_rain_mean"]
    panel["era5_sm_top_anomaly"] = panel["era5_sm_top_m3m3"] - panel["clim_sm_top_mean"]

    panel.to_parquet(out_panel, index=False)

    audit: Dict[str, object] = {
        "panel_rows": int(len(panel)),
        "n_districts": int(panel["district_std"].nunique()),
        "years_range": [int(panel["start_year"].min()), int(panel["start_year"].max())],
        "climatology_baseline_years": f"{mm_start}-{train_end_year} (training period only, leak-free)",
        "missing_rates_pct": {
            col: round(100.0 * float(panel[col].isna().mean()), 2)
            for col in ["chirps_rain_mm", "era5_temp_mean_c", "era5_sm_top_m3m3", "ndvi_mean", "evi_mean", "lst_day_c"]
        },
        "mean_mod13_valid_frac": round(float(panel["mod13_valid_frac"].mean()), 4),
        "mean_mod11_valid_frac": round(float(panel["mod11_valid_frac"].mean()), 4),
    }
    qa_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Environmental preprocessing complete: %d semi-monthly rows saved to %s", len(panel), out_panel)
    return out_panel


if __name__ == "__main__":
    preprocess_environmental_streams()

"""Seasonal feature extraction and intra-seasonal sequence tensor construction."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Maps APY season name to semi-monthly index range [start, end] inclusive (0=Jun1..15 .. 23=May16..31)
SEASON_SEMI_MONTH_RANGES: Dict[str, Tuple[int, int]] = {
    "Kharif": (0, 11),      # Jun Y .. Nov Y (12 steps)
    "Rabi": (8, 19),        # Oct Y .. Mar Y+1 (12 steps)
    "Summer": (14, 23),     # Jan Y+1 .. May Y+1 (10 steps -> resampled to 12)
    "Whole Year": (0, 23),  # Jun Y .. May Y+1 (24 steps -> paired into 12 monthly steps)
}

TEMPORAL_CHANNELS: List[str] = [
    "ndvi_mean",
    "evi_mean",
    "ndvi_anomaly",
    "lst_day_c",
    "lst_night_c",
    "lst_diurnal_range_c",
    "chirps_rain_mm",
    "chirps_rain_anomaly_mm",
    "era5_temp_mean_c",
    "era5_temp_max_c",
    "era5_vpd_kpa",
    "era5_sm_top_m3m3",
    "era5_sm_root_m3m3",
    "era5_et0_mm",
    "era5_srad_mj",
    "mod13_valid_frac",
    "mod11_valid_frac",
]


def resample_sequence_to_length(seq: np.ndarray, target_len: int = 12) -> np.ndarray:
    """Resample a (T_orig, C) seasonal sequence to fixed target_len along relative season phase."""
    t_orig, n_ch = seq.shape
    if t_orig == target_len:
        return seq.astype(np.float32)
    if t_orig == 2 * target_len:
        # Pair consecutive semi-monthly steps into monthly steps (summing precip/ET0? handled by mean rate/sum)
        reshaped = seq.reshape(target_len, 2, n_ch)
        out = np.nanmean(reshaped, axis=1)
        return out.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, t_orig)
    x_new = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, n_ch), dtype=np.float32)
    for c in range(n_ch):
        col = seq[:, c]
        valid = np.isfinite(col)
        if np.sum(valid) >= 2:
            out[:, c] = np.interp(x_new, x_old[valid], col[valid])
        elif np.sum(valid) == 1:
            out[:, c] = float(col[valid][0])
        else:
            out[:, c] = np.nan
    return out


def extract_seasonal_features_and_sequences() -> Tuple[pd.DataFrame, Dict[Tuple[str, int, str], np.ndarray]]:
    """Aggregate semi-monthly panel into district x start_year x season summaries & (12, C) sequences."""
    cfg = load_all_configs()
    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    panel = pd.read_parquet(interim_dir / "karnataka_env_semimonthly_panel.parquet")
    centroids = pd.read_csv(resolve_path(cfg["dataset"]["datasets"]["boundaries"]["centroids_csv"]))[
        ["district_std", "centroid_lat", "centroid_lon", "area_km2"]
    ].rename(columns={"centroid_lat": "district_lat", "centroid_lon": "district_lon"})

    n_steps = int(cfg["model"].get("sequence_representation", {}).get("n_time_steps", 12))

    # Pre-index panel by (district_std, start_year) for fast lookup
    panel = panel.sort_values(["district_std", "start_year", "semi_month_idx"]).reset_index(drop=True)
    grouped = panel.groupby(["district_std", "start_year"])

    summary_rows: List[dict] = []
    sequence_dict: Dict[Tuple[str, int, str], np.ndarray] = {}

    for (d_name, yr), grp in grouped:
        grp_idx = grp.set_index("semi_month_idx")
        for season, (s_idx, e_idx) in SEASON_SEMI_MONTH_RANGES.items():
            sub = grp_idx.reindex(range(s_idx, e_idx + 1))
            if sub["chirps_rain_mm"].notna().sum() < 4:
                continue

            raw_seq = sub[TEMPORAL_CHANNELS].to_numpy(dtype=np.float32)
            fixed_seq = resample_sequence_to_length(raw_seq, target_len=n_steps)
            sequence_dict[(d_name, int(yr), season)] = fixed_seq

            rain_total = float(sub["chirps_rain_mm"].sum(skipna=True))
            clim_rain_total = float(sub["clim_rain_mean"].sum(skipna=True))
            rain_anom_mm = rain_total - clim_rain_total
            rain_anom_pct = (100.0 * rain_anom_mm / max(clim_rain_total, 1.0)) if clim_rain_total > 0 else 0.0
            rain_std = float(sub["chirps_rain_mm"].std(skipna=True))
            rain_mean = float(sub["chirps_rain_mm"].mean(skipna=True))
            rain_cv = rain_std / max(rain_mean, 1e-3)
            et0_total = float(sub["era5_et0_mm"].sum(skipna=True))

            summary_rows.append(
                {
                    "district_std": d_name,
                    "start_year": int(yr),
                    "season_std": season,
                    "worldcover_cropland_frac": float(sub["worldcover_cropland_frac"].dropna().iloc[0])
                    if sub["worldcover_cropland_frac"].notna().any()
                    else np.nan,
                    "season_ndvi_mean": float(sub["ndvi_mean"].mean(skipna=True)),
                    "season_ndvi_max": float(sub["ndvi_max"].max(skipna=True)),
                    "season_ndvi_min": float(sub["ndvi_min"].min(skipna=True)),
                    "season_ndvi_std": float(sub["ndvi_mean"].std(skipna=True)),
                    "season_ndvi_cropland_mean": float(sub["ndvi_cropland_mean"].mean(skipna=True)),
                    "season_evi_mean": float(sub["evi_mean"].mean(skipna=True)),
                    "season_evi_cropland_mean": float(sub["evi_cropland_mean"].mean(skipna=True)),
                    "season_vci_mean": float(sub["vci"].mean(skipna=True)),
                    "season_ndvi_anomaly": float(sub["ndvi_anomaly"].mean(skipna=True)),
                    "season_mod13_valid_frac": float(sub["mod13_valid_frac"].mean(skipna=True)),
                    "season_lst_day_mean_c": float(sub["lst_day_c"].mean(skipna=True)),
                    "season_lst_night_mean_c": float(sub["lst_night_c"].mean(skipna=True)),
                    "season_lst_day_cropland_c": float(sub["lst_day_cropland_c"].mean(skipna=True)),
                    "season_lst_anomaly_c": float(sub["lst_day_anomaly_c"].mean(skipna=True)),
                    "season_clear_sky_days_mean": float(sub["clear_sky_days_mean"].mean(skipna=True)),
                    "season_mod11_valid_frac": float(sub["mod11_valid_frac"].mean(skipna=True)),
                    "season_rainfall_total_mm": rain_total,
                    "season_rainfall_anomaly_mm": rain_anom_mm,
                    "season_rain_anomaly_pct": rain_anom_pct,
                    "season_dry_days_count": float(sub["dry_days_count"].sum(skipna=True)),
                    "season_rain_cv": rain_cv,
                    "season_chirps_valid_frac": float(sub["chirps_valid_frac"].mean(skipna=True)),
                    "season_temp_mean_c": float(sub["era5_temp_mean_c"].mean(skipna=True)),
                    "season_temp_max_c": float(sub["era5_temp_max_c"].max(skipna=True)),
                    "season_temp_min_c": float(sub["era5_temp_min_c"].min(skipna=True)),
                    "season_dewpoint_mean_c": float(sub["era5_dewpoint_mean_c"].mean(skipna=True)),
                    "season_vpd_mean_kpa": float(sub["era5_vpd_kpa"].mean(skipna=True)),
                    "season_vpd_max_kpa": float(sub["era5_vpd_max_kpa"].max(skipna=True)),
                    "season_sm_top_mean": float(sub["era5_sm_top_m3m3"].mean(skipna=True)),
                    "season_sm_root_mean": float(sub["era5_sm_root_m3m3"].mean(skipna=True)),
                    "season_sm_top_anomaly": float(sub["era5_sm_top_anomaly"].mean(skipna=True)),
                    "season_et0_total_mm": et0_total,
                    "season_water_balance_mm": rain_total - et0_total,
                    "season_srad_mean_mj": float(sub["era5_srad_mj"].mean(skipna=True)),
                    "season_heat_stress_days": float(sub["heat_stress_days"].sum(skipna=True)),
                }
            )

    summary_df = pd.DataFrame(summary_rows).merge(centroids, on="district_std", how="left")
    summary_path = interim_dir / "karnataka_seasonal_features.parquet"
    summary_df.to_parquet(summary_path, index=False)

    # Save sequence lookup array compactly
    keys = list(sequence_dict.keys())
    seq_tensor = np.stack([sequence_dict[k] for k in keys], axis=0)
    key_df = pd.DataFrame(keys, columns=["district_std", "start_year", "season_std"])
    key_df.to_parquet(interim_dir / "karnataka_seasonal_sequence_keys.parquet", index=False)
    np.save(interim_dir / "karnataka_seasonal_sequences.npy", seq_tensor)

    logger.info(
        "Extracted seasonal summaries (%d rows) and sequences %s saved to %s",
        len(summary_df),
        seq_tensor.shape,
        summary_path,
    )
    return summary_df, sequence_dict


if __name__ == "__main__":
    extract_seasonal_features_and_sequences()

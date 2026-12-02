"""Exploratory Data Analysis tables and publication-grade visualizations for Karnataka."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def run_eda_pipeline() -> Path:
    """Generate spatial, temporal, crop-wise, and statistical EDA figures and summary tables."""
    cfg = load_all_configs()
    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["settings"]["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["settings"]["paths"]["figures_dir"])
    tab_dir = resolve_path(cfg["settings"]["paths"]["tables_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_parquet(interim_dir / "apy_karnataka_cleaned_all_crops.parquet")
    df_int = pd.read_parquet(processed_dir / "integrated_karnataka_multimodal.parquet")
    env_panel = pd.read_parquet(interim_dir / "karnataka_env_semimonthly_panel.parquet")
    gdf = gpd.read_file(resolve_path(cfg["dataset"]["datasets"]["boundaries"]["raw_geojson"]))

    sns.set_theme(style="whitegrid")

    # 1. Crop-wise descriptive summary across ALL discovered crops (not restricted to 3 crops)
    crop_stats = (
        df_all.groupby(["crop_std", "crop_type", "qualifies_for_dl_modeling"], as_index=False)
        .agg(
            n_obs=("yield_t_ha", "count"),
            n_years=("start_year", "nunique"),
            n_districts=("district_std", "nunique"),
            mean_area_ha=("area_ha", "mean"),
            median_yield_t_ha=("yield_t_ha", "median"),
            iqr_yield_t_ha=("yield_t_ha", lambda s: float(np.percentile(s, 75) - np.percentile(s, 25))),
            cv_yield=("yield_t_ha", lambda s: float(np.std(s) / max(np.mean(s), 1e-6))),
        )
        .sort_values("n_obs", ascending=False)
    )
    crop_stats.to_csv(tab_dir / "eda_all_crops_descriptive_stats.csv", index=False)

    # 2. Spatial map: Karnataka study area, cropland share, mean Kharif rainfall & mean NDVI
    dist_env = (
        df_int[df_int["season_std"] == "Kharif"]
        .groupby("district_std", as_index=False)
        .agg(
            mean_kharif_rain_mm=("season_rainfall_total_mm", "mean"),
            mean_kharif_ndvi=("season_ndvi_mean", "mean"),
            mean_kharif_lst_c=("season_lst_day_mean_c", "mean"),
            cropland_frac=("worldcover_cropland_frac", "mean"),
        )
    )
    gdf_map = gdf.merge(dist_env, on="district_std", how="left")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    gdf_map.plot(column="cropland_frac", cmap="YlGn", legend=True, edgecolor="black", linewidth=0.5, ax=axes[0])
    axes[0].set_title("ESA WorldCover 2021 Cropland Fraction")
    axes[0].set_axis_off()
    gdf_map.plot(column="mean_kharif_rain_mm", cmap="Blues", legend=True, edgecolor="black", linewidth=0.5, ax=axes[1])
    axes[1].set_title("Mean Kharif CHIRPS Rainfall (mm, 2000-2022)")
    axes[1].set_axis_off()
    gdf_map.plot(column="mean_kharif_ndvi", cmap="RdYlGn", legend=True, edgecolor="black", linewidth=0.5, ax=axes[2])
    axes[2].set_title("Mean Kharif MODIS NDVI (2000-2022)")
    axes[2].set_axis_off()
    fig.suptitle("Karnataka District-Level Spatial Environmental & Cropland Patterns", fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_karnataka_spatial_maps.png", dpi=180)
    plt.close(fig)

    # 3. Crop observation counts across discovered qualifying crops (Top 25 + tail annotation)
    fig, ax = plt.subplots(figsize=(11, 7))
    top_c = crop_stats.head(30).iloc[::-1]
    sns.barplot(data=top_c, y="crop_std", x="n_obs", hue="crop_type", dodge=False, ax=ax)
    ax.set_title(f"Karnataka Historical Crop Observations (Top 30 of {len(crop_stats)} Standardized Crops)")
    ax.set_xlabel("Usable District x Season x Year Observations")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_crop_observation_counts.png", dpi=180)
    plt.close(fig)

    # 4. State-level temporal climate & vegetation trajectory (2000-2022)
    yr_env = (
        env_panel.groupby("start_year", as_index=False)
        .agg(
            annual_rain_mm=("chirps_rain_mm", "sum"),
            mean_ndvi=("ndvi_mean", "mean"),
            mean_lst_day_c=("lst_day_c", "mean"),
            mean_vci=("vci", "mean"),
            mean_sm_top=("era5_sm_top_m3m3", "mean"),
        )
    )
    yr_env["annual_rain_mm"] = yr_env["annual_rain_mm"] / max(env_panel["district_std"].nunique(), 1)
    yr_env.to_csv(tab_dir / "eda_statewide_annual_env_trends.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].bar(yr_env["start_year"], yr_env["annual_rain_mm"], color="#3b82f6", alpha=0.8)
    axes[0].set_ylabel("Mean District Rain (mm/yr)")
    axes[0].set_title("Karnataka Statewide Environmental & Vegetation Time Series (2000-2022)")
    axes[1].plot(yr_env["start_year"], yr_env["mean_ndvi"], marker="o", color="#15803d", label="MODIS NDVI")
    axes[1].set_ylabel("Mean NDVI")
    axes[1].legend(loc="upper left")
    axes[2].plot(yr_env["start_year"], yr_env["mean_lst_day_c"], marker="s", color="#dc2626", label="MOD11A2 Day LST (C)")
    axes[2].set_ylabel("Mean Day LST (°C)")
    axes[2].set_xlabel("Agricultural Start Year")
    axes[2].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_temporal_environmental_trends.png", dpi=180)
    plt.close(fig)

    # 5. Seasonal comparison & correlation matrix across environmental features & within-crop yield z-score
    df_int = df_int.copy()
    df_int["crop_season_mean_log"] = df_int.groupby(["crop_std", "season_std"])["log_yield"].transform("mean")
    df_int["crop_season_std_log"] = df_int.groupby(["crop_std", "season_std"])["log_yield"].transform("std").clip(lower=0.1)
    df_int["within_crop_z"] = (df_int["log_yield"] - df_int["crop_season_mean_log"]) / df_int["crop_season_std_log"]

    corr_cols = [
        "within_crop_z",
        "season_ndvi_mean",
        "season_evi_mean",
        "season_vci_mean",
        "season_ndvi_anomaly",
        "season_lst_day_mean_c",
        "season_rainfall_total_mm",
        "season_rain_anomaly_pct",
        "season_dry_days_count",
        "season_temp_mean_c",
        "season_vpd_mean_kpa",
        "season_sm_top_mean",
        "season_sm_root_mean",
        "season_water_balance_mm",
    ]
    corr_mat = df_int[corr_cols].corr()
    corr_mat.to_csv(tab_dir / "eda_multimodal_correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Multimodal Feature & Within-Crop Yield Variability Correlation Matrix (Karnataka)")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_correlation_heatmap.png", dpi=180)
    plt.close(fig)

    # 6. Seasonal distribution of NDVI, Rainfall, and VPD
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    sns.boxplot(data=df_int, x="season_std", y="season_ndvi_mean", ax=axes[0])
    axes[0].set_title("Seasonal MODIS NDVI Distribution")
    axes[0].set_xlabel("")
    sns.boxplot(data=df_int, x="season_std", y="season_rainfall_total_mm", ax=axes[1])
    axes[1].set_title("Seasonal CHIRPS Rainfall (mm)")
    axes[1].set_xlabel("")
    sns.boxplot(data=df_int, x="season_std", y="season_vpd_mean_kpa", ax=axes[2])
    axes[2].set_title("Seasonal ERA5-Land VPD (kPa)")
    axes[2].set_xlabel("")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_seasonal_environmental_boxplots.png", dpi=180)
    plt.close(fig)

    # 7. Missingness & Modality Quality Coverage summary table
    miss_tbl = pd.DataFrame(
        {
            "column": df_int.columns,
            "missing_count": [int(df_int[c].isna().sum()) for c in df_int.columns],
            "missing_pct": [round(100.0 * float(df_int[c].isna().mean()), 3) for c in df_int.columns],
            "dtype": [str(df_int[c].dtype) for c in df_int.columns],
        }
    )
    miss_tbl.to_csv(tab_dir / "eda_missingness_audit.csv", index=False)

    eda_summary = {
        "n_all_crop_apy_rows": int(len(df_all)),
        "n_integrated_modeling_rows": int(len(df_int)),
        "n_standardized_crops_in_apy": int(df_all["crop_std"].nunique()),
        "n_modeling_crops": int(df_int["crop_std"].nunique()),
        "n_districts": int(df_int["district_std"].nunique()),
        "years_covered": [int(df_int["start_year"].min()), int(df_int["start_year"].max())],
        "top_correlations_with_within_crop_yield_z": {
            k: round(float(v), 4)
            for k, v in corr_mat["within_crop_z"].drop("within_crop_z").abs().sort_values(ascending=False).head(8).items()
        },
    }
    (tab_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    logger.info("EDA pipeline complete; figures saved in %s and tables in %s", fig_dir, tab_dir)
    return fig_dir


if __name__ == "__main__":
    run_eda_pipeline()

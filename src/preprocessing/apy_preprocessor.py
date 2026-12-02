"""Preprocessing and quality filtering for Karnataka DES/APY agricultural statistics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.crop_discovery.discover import parse_apy_start_year, standardize_crop_name
from src.data_acquisition.boundaries_downloader import standardize_district_name
from src.utils.config import load_all_configs, resolve_path
from src.utils.constants import DISTRICT_SPLIT_LINEAGE, SEASON_ALIAS_MAP
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def preprocess_apy_data() -> Tuple[Path, Path]:
    """Clean, validate, and standardize Karnataka APY agricultural statistics."""
    cfg = load_all_configs()
    apy_raw_path = resolve_path(cfg["dataset"]["datasets"]["apy"]["raw_file"])
    inv_path = resolve_path(cfg["settings"]["paths"]["crop_inventory_dir"]) / "crop_inventory_full.csv"
    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    out_all = interim_dir / "apy_karnataka_cleaned_all_crops.parquet"
    out_dl = interim_dir / "apy_karnataka_modeling_eligible.parquet"
    qa_report = interim_dir / "apy_preprocessing_audit.json"

    df = pd.read_csv(apy_raw_path)
    raw_count = len(df)

    df["district_raw"] = df["district_name"].astype(str).str.strip()
    df["district_std"] = df["district_raw"].map(standardize_district_name)
    df["crop_raw"] = df["crop_name"].astype(str).str.strip()
    df["crop_std"] = df["crop_raw"].map(standardize_crop_name)
    df["season_std"] = df["season"].astype(str).str.strip().str.lower().map(SEASON_ALIAS_MAP).fillna(df["season"].astype(str).str.strip())
    df["start_year"] = df["year"].map(parse_apy_start_year)
    df["agricultural_year"] = df["start_year"].map(lambda y: f"{y}-{y+1}")

    # 1. Remove aggregate 'Total' season rows so Kharif+Rabi+Summer are never double-counted
    exclude_seasons = set(cfg["dataset"]["crop_discovery"]["exclude_seasons"])
    n_total_season = int(df["season_std"].isin(exclude_seasons).sum())
    df = df[~df["season_std"].isin(exclude_seasons)].copy()

    # 2. Verify positive area and production-backed yield (drop coerced zero-yield placeholders where production is NaN)
    n_missing_prod = int(df["production"].isna().sum())
    n_nonpos_area = int((df["area"].isna() | (df["area"] <= 0)).sum())
    n_nonpos_yield = int((df["yield"].isna() | (df["yield"] <= 0)).sum())
    df = df[df["production"].notna() & (df["area"] > 0) & (df["yield"] > 0)].copy()

    # 3. Verify yield = production / area consistency
    computed_yield = df["production"] / df["area"]
    max_yield_diff = float((df["yield"] - computed_yield).abs().max())
    df["yield_t_ha"] = df["yield"].astype(np.float64)
    df["area_ha"] = df["area"].astype(np.float64)
    df["production_t"] = df["production"].astype(np.float64)
    df["log_yield"] = np.log1p(df["yield_t_ha"])
    df["log_area_ha"] = np.log1p(df["area_ha"])

    # 4. Flag administrative boundary split events explicitly (especially Ballari & Vijayanagara in 2022-2023)
    def _is_boundary_split_row(row: pd.Series) -> bool:
        d = row["district_std"]
        y = int(row["start_year"])
        # Vijayanagara split out of Ballari starting 2022-2023; geoBoundaries 2021 polygon is undivided Ballari
        if y >= 2022 and d in ("Ballari", "Vijayanagara"):
            return True
        return False

    df["boundary_split_event"] = df.apply(_is_boundary_split_row, axis=1)
    df["is_split_district_post_creation"] = df["district_std"].isin(DISTRICT_SPLIT_LINEAGE.keys())

    # 5. Deduplicate on primary panel key (district_std, crop_std, season_std, start_year)
    key_cols = ["district_std", "crop_std", "season_std", "start_year"]
    n_dups = int(df.duplicated(subset=key_cols, keep="first").sum())
    if n_dups > 0:
        logger.warning("Dropping %d duplicate APY keys.", n_dups)
        df = df.drop_duplicates(subset=key_cols, keep="first").copy()

    # 6. Merge crop discovery qualification flags
    inv_df = pd.read_csv(inv_path)[["standardized_crop_name", "qualifies_for_dl_modeling", "crop_type", "exclusion_reason"]]
    df = df.merge(inv_df, left_on="crop_std", right_on="standardized_crop_name", how="left", suffixes=("", "_inv"))
    df["crop_type"] = df["crop_type"].fillna("Unknown")

    keep_cols = [
        "district_std",
        "district_raw",
        "district_code",
        "crop_std",
        "crop_raw",
        "crop_code",
        "crop_type",
        "season_std",
        "agricultural_year",
        "start_year",
        "area_ha",
        "log_area_ha",
        "production_t",
        "yield_t_ha",
        "log_yield",
        "boundary_split_event",
        "qualifies_for_dl_modeling",
        "exclusion_reason",
    ]
    df_all = df[keep_cols].sort_values(key_cols).reset_index(drop=True)
    df_all.to_parquet(out_all, index=False)

    # Filter to multimodal study window (2000-2022) and qualifying crops, plus exclude Vijayanagara polygon mismatch
    mm_start = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    mm_end = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"])
    df_dl = df_all[
        (df_all["qualifies_for_dl_modeling"] == True)
        & (df_all["start_year"] >= mm_start)
        & (df_all["start_year"] <= mm_end)
        & (df_all["district_std"] != "Vijayanagara")  # No separate polygon in 2021 ADM2; explicitly excluded & documented
    ].copy().reset_index(drop=True)
    df_dl.to_parquet(out_dl, index=False)

    audit: Dict[str, object] = {
        "raw_karnataka_rows": int(raw_count),
        "dropped_total_season_rows": n_total_season,
        "dropped_missing_production_rows": n_missing_prod,
        "dropped_nonpositive_area_rows": n_nonpos_area,
        "dropped_nonpositive_yield_rows": n_nonpos_yield,
        "dropped_duplicate_keys": n_dups,
        "max_abs_diff_yield_vs_prod_over_area": max_yield_diff,
        "cleaned_all_crops_rows": int(len(df_all)),
        "modeling_eligible_rows": int(len(df_dl)),
        "modeling_crops_count": int(df_dl["crop_std"].nunique()),
        "modeling_districts_count": int(df_dl["district_std"].nunique()),
        "boundary_split_flagged_rows_in_modeling": int(df_dl["boundary_split_event"].sum()),
        "vijayanagara_2022_rows_excluded_due_to_polygon_mismatch": int((df_all["district_std"] == "Vijayanagara").sum()),
    }
    qa_report.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(
        "APY preprocessing complete: %d all-crop rows, %d modeling-eligible rows (%d crops, %d districts).",
        len(df_all),
        len(df_dl),
        df_dl["crop_std"].nunique(),
        df_dl["district_std"].nunique(),
    )
    return out_all, out_dl


if __name__ == "__main__":
    preprocess_apy_data()

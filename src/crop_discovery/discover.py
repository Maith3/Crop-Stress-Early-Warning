"""Programmatic crop discovery and inventory generation from Karnataka DES/APY data."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Transparent spelling/whitespace normalization map (preserves distinct agricultural commodities)
CROP_SPELLING_MAP: Dict[str, str] = {
    "Rapeseed &Mustard": "Rapeseed & Mustard",
    "Moong(Green Gram)": "Moong (Green Gram)",
    "Cowpea(Lobia)": "Cowpea (Lobia)",
    "Cotton(Lint)": "Cotton (Lint)",
    "Atcanut (Raw)": "Arecanut (Raw)",
    "Arcanut (Processed)": "Arecanut (Processed)",
    "Sannhamp": "Sunnhemp",
}


def standardize_crop_name(raw_name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw_name).strip())
    return CROP_SPELLING_MAP.get(cleaned, cleaned)


def parse_apy_start_year(year_str: str) -> int:
    match = re.match(r"^(\d{4})", str(year_str).strip())
    if not match:
        raise ValueError(f"Unparseable agricultural year: {year_str!r}")
    return int(match.group(1))


def run_crop_discovery() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Inspect Karnataka APY records and programmatically determine qualifying crops."""
    cfg = load_all_configs()
    apy_path = resolve_path(cfg["dataset"]["datasets"]["apy"]["raw_file"])
    disc_cfg = cfg["dataset"]["crop_discovery"]
    mm_start = int(cfg["settings"]["temporal_scope"]["multimodal_start_year"])
    mm_end = int(cfg["settings"]["temporal_scope"]["multimodal_end_year"])

    inv_dir = resolve_path(cfg["settings"]["paths"]["crop_inventory_dir"])
    inv_dir.mkdir(parents=True, exist_ok=True)
    docs_path = resolve_path("docs/crop_inventory.md")
    docs_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(apy_path)
    df["crop_raw"] = df["crop_name"].astype(str).str.strip()
    df["crop_std"] = df["crop_raw"].map(standardize_crop_name)
    df["season_clean"] = df["season"].astype(str).str.strip()
    df["start_year"] = df["year"].map(parse_apy_start_year)

    exclude_seasons = set(disc_cfg["exclude_seasons"])
    agg_patterns = [re.compile(p, re.IGNORECASE) for p in disc_cfg["exclude_aggregate_patterns"]]

    df_seasonal = df[~df["season_clean"].isin(exclude_seasons)].copy()

    rows: List[dict] = []
    for crop_std, grp_all in df.groupby("crop_std"):
        grp = df_seasonal[df_seasonal["crop_std"] == crop_std]
        grp_mm = grp[(grp["start_year"] >= mm_start) & (grp["start_year"] <= mm_end)]

        raw_names = sorted(grp_all["crop_raw"].unique().tolist())
        crop_types = sorted(grp_all["crop_type"].dropna().astype(str).unique().tolist())
        n_seasonal = len(grp)
        n_mm = len(grp_mm)
        n_years_all = int(grp["start_year"].nunique()) if n_seasonal else 0
        n_years_mm = int(grp_mm["start_year"].nunique()) if n_mm else 0
        n_dist_all = int(grp["district_name"].nunique()) if n_seasonal else 0
        n_dist_mm = int(grp_mm["district_name"].nunique()) if n_mm else 0
        seasons = sorted(grp["season_clean"].unique().tolist()) if n_seasonal else []

        area_valid = int((grp_mm["area"].notna() & (grp_mm["area"] > 0)).sum()) if n_mm else 0
        prod_valid = int(grp_mm["production"].notna().sum()) if n_mm else 0
        # Rows with missing production had yield coerced to 0.0 in the raw mirror; treat only production-backed yields as valid
        valid_yield_mask = grp_mm["production"].notna() & grp_mm["yield"].notna() & (grp_mm["yield"] > 0)
        yield_valid = int(valid_yield_mask.sum()) if n_mm else 0

        area_pos_pct = (100.0 * area_valid / n_mm) if n_mm else 0.0
        prod_miss_pct = (100.0 * (1.0 - prod_valid / n_mm)) if n_mm else 100.0
        yield_miss_pct = (100.0 * (1.0 - yield_valid / n_mm)) if n_mm else 100.0

        yr_med = grp_mm.loc[valid_yield_mask].groupby("start_year")["yield"].median()
        if len(yr_med) >= 2 and float(yr_med.min()) > 0:
            annual_ratio = float(yr_med.max() / yr_med.min())
        else:
            annual_ratio = 1.0

        reasons: List[str] = []
        if any(pat.search(crop_std) for pat in agg_patterns):
            reasons.append("Aggregate/residual crop category ('Other ...')")
        if n_mm < int(disc_cfg["min_usable_observations"]):
            reasons.append(f"Insufficient multimodal observations ({n_mm} < {disc_cfg['min_usable_observations']})")
        if n_years_mm < int(disc_cfg["min_years_covered"]):
            reasons.append(f"Insufficient year coverage ({n_years_mm} < {disc_cfg['min_years_covered']})")
        if n_dist_mm < int(disc_cfg["min_districts_covered"]):
            reasons.append(f"Insufficient district coverage ({n_dist_mm} < {disc_cfg['min_districts_covered']})")
        if yield_miss_pct > float(disc_cfg["max_missing_yield_pct"]):
            reasons.append(f"Excessive missing yield ({yield_miss_pct:.1f}% > {disc_cfg['max_missing_yield_pct']}%)")
        if area_pos_pct < float(disc_cfg["min_positive_area_pct"]):
            reasons.append(f"Low positive area coverage ({area_pos_pct:.1f}% < {disc_cfg['min_positive_area_pct']}%)")
        if annual_ratio > float(disc_cfg.get("max_annual_median_yield_ratio", 100.0)):
            reasons.append(f"Inconsistent yield unit regime across years (max/min annual median ratio={annual_ratio:.1f}x)")

        qualifies = len(reasons) == 0
        rows.append(
            {
                "standardized_crop_name": crop_std,
                "original_crop_names": "; ".join(raw_names),
                "crop_type": "; ".join(crop_types),
                "raw_rows_total": int(len(grp_all)),
                "seasonal_rows_1997_2022": int(n_seasonal),
                "multimodal_rows_2000_2022": int(n_mm),
                "years_covered_all": n_years_all,
                "years_covered_multimodal": n_years_mm,
                "min_year": str(grp["year"].min()) if n_seasonal else "",
                "max_year": str(grp["year"].max()) if n_seasonal else "",
                "districts_all": n_dist_all,
                "districts_multimodal": n_dist_mm,
                "seasons": "; ".join(seasons),
                "area_positive_pct": round(area_pos_pct, 2),
                "production_missing_pct": round(prod_miss_pct, 2),
                "yield_missing_pct": round(yield_miss_pct, 2),
                "qualifies_for_descriptive_eda": bool(n_seasonal > 0),
                "qualifies_for_dl_modeling": qualifies,
                "exclusion_reason": "Qualified" if qualifies else "; ".join(reasons),
            }
        )

    inv_df = (
        pd.DataFrame(rows)
        .sort_values(["qualifies_for_dl_modeling", "multimodal_rows_2000_2022"], ascending=[False, False])
        .reset_index(drop=True)
    )
    inv_csv = inv_dir / "crop_inventory_full.csv"
    inv_df.to_csv(inv_csv, index=False)

    qualified_crops = inv_df[inv_df["qualifies_for_dl_modeling"]]["standardized_crop_name"].tolist()
    excluded_crops = inv_df[~inv_df["qualifies_for_dl_modeling"]][
        ["standardized_crop_name", "multimodal_rows_2000_2022", "years_covered_multimodal", "exclusion_reason"]
    ].to_dict(orient="records")

    summary = {
        "total_raw_crop_names": int(df["crop_raw"].nunique()),
        "total_standardized_crops": int(len(inv_df)),
        "qualified_for_dl_modeling_count": len(qualified_crops),
        "qualified_crops": qualified_crops,
        "excluded_count": len(excluded_crops),
        "excluded_crops": excluded_crops,
        "selection_criteria": disc_cfg,
        "multimodal_year_window": f"{mm_start}-{mm_end} (start years)",
        "note_on_total_season": "Excluded 'Total' summary rows to avoid double-counting Kharif/Rabi/Summer records.",
    }
    (inv_dir / "crop_inventory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate markdown documentation directly from discovered inventory
    md_lines = [
        "# Karnataka Crop Discovery & Inventory",
        "",
        "Generated programmatically from `data/raw/apy/karnataka_apy_raw.csv` without any hardcoded crop list.",
        "",
        "## Selection Criteria (`config/dataset_config.yaml`)",
        f"- Exclude aggregate `season == 'Total'` rows (preventing double-counting across Kharif/Rabi/Summer).",
        f"- Exclude residual aggregate crop categories matching `{disc_cfg['exclude_aggregate_patterns']}`.",
        f"- Study period overlapping satellite/reanalysis data: `{mm_start}`–`{mm_end}` (`{mm_start}-{mm_start+1}` to `{mm_end}-{mm_end+1}`).",
        f"- Minimum usable multimodal observations: `{disc_cfg['min_usable_observations']}`",
        f"- Minimum agricultural years covered: `{disc_cfg['min_years_covered']}`",
        f"- Minimum Karnataka districts covered: `{disc_cfg['min_districts_covered']}`",
        f"- Maximum missing yield percentage: `{disc_cfg['max_missing_yield_pct']}%`",
        f"- Minimum positive area percentage: `{disc_cfg['min_positive_area_pct']}%`",
        "",
        "## Summary",
        f"- Raw distinct crop names discovered: **{summary['total_raw_crop_names']}**",
        f"- Standardized crop entities: **{summary['total_standardized_crops']}**",
        f"- Crops qualifying for deep-learning modeling: **{summary['qualified_for_dl_modeling_count']}**",
        f"- Crops excluded from deep-learning training (retained in EDA/inventory): **{summary['excluded_count']}**",
        "",
        "## Full Crop Inventory",
        "",
        inv_df[
            [
                "standardized_crop_name",
                "crop_type",
                "seasonal_rows_1997_2022",
                "multimodal_rows_2000_2022",
                "years_covered_multimodal",
                "districts_multimodal",
                "seasons",
                "yield_missing_pct",
                "qualifies_for_dl_modeling",
                "exclusion_reason",
            ]
        ].to_markdown(index=False),
        "",
    ]
    docs_path.write_text("\n".join(md_lines), encoding="utf-8")

    logger.info(
        "Crop discovery complete: %d standardized crops -> %d qualified for DL, %d excluded.",
        len(inv_df),
        len(qualified_crops),
        len(excluded_crops),
    )
    return inv_df, summary


if __name__ == "__main__":
    run_crop_discovery()

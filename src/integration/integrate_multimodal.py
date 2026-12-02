"""Multimodal integration combining APY statistics with satellite, rainfall, weather, and sequence tensors."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.features.seasonal_features import TEMPORAL_CHANNELS
from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def integrate_multimodal_dataset() -> Tuple[Path, Path]:
    """Join cleaned APY records with environmental seasonal features and temporal sequences."""
    cfg = load_all_configs()
    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["settings"]["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    df_apy = pd.read_parquet(interim_dir / "apy_karnataka_modeling_eligible.parquet")
    df_env = pd.read_parquet(interim_dir / "karnataka_seasonal_features.parquet")
    key_df = pd.read_parquet(interim_dir / "karnataka_seasonal_sequence_keys.parquet")
    seq_arr = np.load(interim_dir / "karnataka_seasonal_sequences.npy")

    key_df["seq_row_idx"] = np.arange(len(key_df), dtype=np.int32)

    join_cols = ["district_std", "start_year", "season_std"]
    merged = (
        df_apy.merge(df_env, on=join_cols, how="inner")
        .merge(key_df, on=join_cols, how="inner")
        .sort_values(["start_year", "district_std", "crop_std", "season_std"])
        .reset_index(drop=True)
    )

    # Check zero duplicate panel keys
    panel_key = ["district_std", "crop_std", "season_std", "start_year"]
    n_dups = int(merged.duplicated(subset=panel_key).sum())
    if n_dups > 0:
        raise ValueError(f"Found {n_dups} duplicate keys in integrated multimodal dataset!")

    # Match sequences cleanly to merged rows
    row_seqs = seq_arr[merged["seq_row_idx"].to_numpy()]
    merged = merged.drop(columns=["seq_row_idx"])

    out_parquet = processed_dir / "integrated_karnataka_multimodal.parquet"
    out_csv = processed_dir / "integrated_karnataka_multimodal.csv"
    out_seq = processed_dir / "integrated_karnataka_sequences.npy"
    out_meta = processed_dir / "integration_summary.json"

    merged.to_parquet(out_parquet, index=False)
    merged.to_csv(out_csv, index=False)
    np.save(out_seq, row_seqs.astype(np.float32))

    summary: Dict[str, object] = {
        "integrated_rows": int(len(merged)),
        "sequence_tensor_shape": list(row_seqs.shape),
        "temporal_channels": TEMPORAL_CHANNELS,
        "n_crops": int(merged["crop_std"].nunique()),
        "crops": sorted(merged["crop_std"].unique().tolist()),
        "n_districts": int(merged["district_std"].nunique()),
        "seasons": sorted(merged["season_std"].unique().tolist()),
        "start_year_range": [int(merged["start_year"].min()), int(merged["start_year"].max())],
        "apy_rows_before_join": int(len(df_apy)),
        "dropped_unmatched_rows": int(len(df_apy) - len(merged)),
        "duplicate_panel_keys": n_dups,
    }
    out_meta.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Multimodal integration complete: %d rows, tensor %s saved to %s",
        len(merged),
        row_seqs.shape,
        out_parquet,
    )
    return out_parquet, out_seq


if __name__ == "__main__":
    integrate_multimodal_dataset()

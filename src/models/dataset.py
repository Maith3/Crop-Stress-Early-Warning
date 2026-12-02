"""Deep-learning spatial patch + context dataset preparation (leak-free temporal splits)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

SPATIAL_CHANNEL_NAMES: List[str] = [
    "ndvi_mean",
    "evi_mean",
    "ndvi_anomaly",
    "lst_day_c",
    "lst_night_c",
    "lst_day_anomaly_c",
    "worldcover_cropland_frac",
    "district_mask",
]


class KarnatakaSpatialCNNDataset(Dataset):
    """PyTorch Dataset indexing unique geospatial district patches (P, C, H, W) + context vectors."""

    def __init__(
        self,
        patches: np.ndarray,
        patch_idx: np.ndarray,
        x_ctx: np.ndarray,
        crop_idx: np.ndarray,
        district_idx: np.ndarray,
        season_idx: np.ndarray,
        baseline_log: np.ndarray,
        crop_scale: np.ndarray,
        y_log: np.ndarray,
        y_raw: np.ndarray,
    ) -> None:
        self.patches = torch.from_numpy(patches.astype(np.float32))
        self.patch_idx = torch.from_numpy(patch_idx.astype(np.int64))
        self.x_ctx = torch.from_numpy(x_ctx.astype(np.float32))
        self.crop_idx = torch.from_numpy(crop_idx.astype(np.int64))
        self.district_idx = torch.from_numpy(district_idx.astype(np.int64))
        self.season_idx = torch.from_numpy(season_idx.astype(np.int64))
        self.baseline_log = torch.from_numpy(baseline_log.astype(np.float32))
        self.crop_scale = torch.from_numpy(crop_scale.astype(np.float32))
        self.y_log = torch.from_numpy(y_log.astype(np.float32))
        self.y_raw = torch.from_numpy(y_raw.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y_log)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x_img": self.patches[self.patch_idx[idx]],
            "x_ctx": self.x_ctx[idx],
            "crop_idx": self.crop_idx[idx],
            "district_idx": self.district_idx[idx],
            "season_idx": self.season_idx[idx],
            "baseline_log": self.baseline_log[idx],
            "crop_scale": self.crop_scale[idx],
            "y_log": self.y_log[idx],
            "y_raw": self.y_raw[idx],
        }


def _extract_district_patch(
    grid_6ch: np.ndarray,
    cropland_2km: np.ndarray,
    district_grid_2km: np.ndarray,
    d_id: int,
    patch_size: int = 48,
) -> np.ndarray:
    """Crop an (8, P, P) spatial raster patch centered on the district mask centroid."""
    ys, xs = np.where(district_grid_2km == d_id)
    if len(ys) == 0:
        raise ValueError(f"District ID {d_id} has zero pixels in 2km Karnataka grid.")
    cy = int(round(float(np.mean(ys))))
    cx = int(round(float(np.mean(xs))))
    half = patch_size // 2
    h, w = district_grid_2km.shape

    # Zero-pad spatial grid cleanly at state borders
    pad_g = np.pad(grid_6ch.astype(np.float32), ((0, 0), (half, half), (half, half)), mode="constant", constant_values=np.nan)
    pad_c = np.pad(cropland_2km.astype(np.float32), ((half, half), (half, half)), mode="constant", constant_values=0.0)
    pad_d = np.pad((district_grid_2km == d_id).astype(np.float32), ((half, half), (half, half)), mode="constant", constant_values=0.0)

    r0, c0 = cy, cx  # because padded by half, center (cy+half, cx+half) -> slice [cy : cy+patch_size]
    sub_6 = pad_g[:, r0 : r0 + patch_size, c0 : c0 + patch_size]
    sub_c = pad_c[r0 : r0 + patch_size, c0 : c0 + patch_size][None, :, :]
    sub_d = pad_d[r0 : r0 + patch_size, c0 : c0 + patch_size][None, :, :]
    return np.concatenate([sub_6, sub_c, sub_d], axis=0).astype(np.float32)


def _fit_impute_and_standardize_patches(
    patches: np.ndarray,
    patch_is_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-channel medians, means, and stds strictly on training patches (first 7 channels; keep binary mask 0/1)."""
    tr = patches[patch_is_train]
    n_ch = patches.shape[1]
    medians = np.zeros(n_ch, dtype=np.float32)
    means = np.zeros(n_ch, dtype=np.float32)
    stds = np.ones(n_ch, dtype=np.float32)

    out = patches.copy()
    for c in range(n_ch - 1):  # leave channel 7 (district_mask) unscaled in {0, 1}
        med = float(np.nanmedian(tr[:, c, :, :]))
        if not np.isfinite(med):
            med = 0.0
        medians[c] = med
        out[:, c, :, :] = np.where(np.isfinite(out[:, c, :, :]), out[:, c, :, :], med)

        tr_clean = out[patch_is_train, c, :, :]
        mu = float(np.mean(tr_clean))
        sd = float(np.std(tr_clean))
        if sd < 1e-6:
            sd = 1.0
        means[c] = mu
        stds[c] = sd
        out[:, c, :, :] = (out[:, c, :, :] - mu) / sd
    return out.astype(np.float32), medians, means, stds


def _fit_impute_and_standardize_2d(arr: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit context medians, means, and stds on training rows ONLY and transform all rows."""
    train_vals = arr[train_mask]
    medians = np.nanmedian(train_vals, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)

    out = arr.copy()
    for c in range(arr.shape[1]):
        col = out[:, c]
        out[:, c] = np.where(np.isfinite(col), col, medians[c])

    tr_clean = out[train_mask]
    means = np.mean(tr_clean, axis=0)
    stds = np.std(tr_clean, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    out = (out - means[None, :]) / stds[None, :]
    return out.astype(np.float32), medians.astype(np.float32), means.astype(np.float32), stds.astype(np.float32)


def prepare_deep_learning_dataset() -> Tuple[Path, Path]:
    """Build leak-free train/val/test spatial patch & context dataset for MultimodalSpatialCNN."""
    cfg = load_all_configs()
    interim_dir = resolve_path(cfg["settings"]["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["settings"]["paths"]["processed_dir"])
    split_cfg = cfg["model"]["splitting"]
    patch_size = int(cfg["model"]["spatial_patches"]["patch_size"])
    ctx_cols: List[str] = list(cfg["model"]["context_features"]["numeric_features"])

    df = pd.read_parquet(processed_dir / "integrated_karnataka_multimodal.parquet")
    sp = np.load(interim_dir / "karnataka_spatial_seasonal_grids.npz")

    grids = sp["grids"]  # (K, 6, H, W)
    sp_years = sp["years"]
    sp_seasons = sp["seasons"]
    district_grid_2km = sp["district_grid_2km"]
    cropland_2km = sp["cropland_2km"]
    name_to_id = {str(n): int(i) for n, i in zip(sp["district_names"], sp["district_ids"])}
    ys_map = {(int(y), str(s)): idx for idx, (y, s) in enumerate(zip(sp_years, sp_seasons))}

    train_end = int(split_cfg["train_end_start_year"])
    val_years = set(int(y) for y in split_cfg["val_start_years"])
    test_years = set(int(y) for y in split_cfg["test_start_years"])

    split = np.where(
        df["start_year"] <= train_end,
        "train",
        np.where(df["start_year"].isin(val_years), "val", np.where(df["start_year"].isin(test_years), "test", "other")),
    )
    has_grid = np.array([(int(y), str(s)) in ys_map and str(d) in name_to_id for d, y, s in zip(df["district_std"], df["start_year"], df["season_std"])])
    keep_mask = (split != "other") & has_grid
    df = df[keep_mask].copy().reset_index(drop=True)
    split = split[keep_mask]
    df["split"] = split

    # Extract unique geospatial patches (district, start_year, season) once to keep dataset compact
    unique_keys = df[["district_std", "start_year", "season_std"]].drop_duplicates().reset_index(drop=True)
    key_to_patch_idx = {
        (r["district_std"], int(r["start_year"]), r["season_std"]): idx
        for idx, r in unique_keys.iterrows()
    }
    patch_list = []
    patch_is_train = np.zeros(len(unique_keys), dtype=bool)
    for idx, r in unique_keys.iterrows():
        g_idx = ys_map[(int(r["start_year"]), r["season_std"])]
        d_id = name_to_id[r["district_std"]]
        patch_list.append(_extract_district_patch(grids[g_idx], cropland_2km, district_grid_2km, d_id, patch_size=patch_size))
        patch_is_train[idx] = int(r["start_year"]) <= train_end

    raw_patches = np.stack(patch_list, axis=0)  # (P, 8, H, W)
    patches_norm, p_med, p_mean, p_std = _fit_impute_and_standardize_patches(raw_patches, patch_is_train)

    patch_idx = np.array(
        [key_to_patch_idx[(d, int(y), s)] for d, y, s in zip(df["district_std"], df["start_year"], df["season_std"])],
        dtype=np.int64,
    )

    train_mask = split == "train"
    x_ctx_raw = df[ctx_cols].to_numpy(dtype=np.float32)
    x_ctx, ctx_med, ctx_mean, ctx_std = _fit_impute_and_standardize_2d(x_ctx_raw, train_mask)

    def _encode_cat(series: pd.Series, tr_mask: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
        tr_cats = sorted(series[tr_mask].astype(str).unique().tolist())
        vocab = {"<UNK>": 0}
        for i, cat in enumerate(tr_cats, start=1):
            vocab[cat] = i
        encoded = series.astype(str).map(lambda x: vocab.get(x, 0)).to_numpy(dtype=np.int64)
        return encoded, vocab

    crop_idx, crop_vocab = _encode_cat(df["crop_std"], train_mask)
    district_idx, district_vocab = _encode_cat(df["district_std"], train_mask)
    season_idx, season_vocab = _encode_cat(df["season_std"], train_mask)

    tr_df = df[train_mask]
    global_mean_log = float(tr_df["log_yield"].mean())
    global_std_log = max(float(tr_df["log_yield"].std()), 0.1)

    crop_means = tr_df.groupby("crop_std")["log_yield"].mean().to_dict()
    crop_stds = tr_df.groupby("crop_std")["log_yield"].std().to_dict()
    cs_means = tr_df.groupby(["crop_std", "season_std"])["log_yield"].mean().to_dict()
    cs_stds = tr_df.groupby(["crop_std", "season_std"])["log_yield"].std().to_dict()

    baseline_log = np.array(
        [cs_means.get((c, s), crop_means.get(c, global_mean_log)) for c, s in zip(df["crop_std"], df["season_std"])],
        dtype=np.float32,
    )
    crop_scale = np.array(
        [
            max(float(cs_stds.get((c, s), crop_stds.get(c, global_std_log)) or global_std_log), 0.10)
            for c, s in zip(df["crop_std"], df["season_std"])
        ],
        dtype=np.float32,
    )

    df["baseline_log_yield"] = baseline_log
    df["crop_scale_log_yield"] = crop_scale
    df["target_within_crop_z"] = (df["log_yield"].to_numpy(dtype=np.float32) - baseline_log) / crop_scale

    out_npz = processed_dir / "dl_dataset.npz"
    out_meta = processed_dir / "dl_metadata.parquet"
    out_artifacts = processed_dir / "dl_preprocessing_artifacts.json"

    np.savez_compressed(
        out_npz,
        patches=patches_norm,
        patch_idx=patch_idx,
        x_ctx=x_ctx,
        crop_idx=crop_idx,
        district_idx=district_idx,
        season_idx=season_idx,
        baseline_log=baseline_log,
        crop_scale=crop_scale,
        y_log=df["log_yield"].to_numpy(dtype=np.float32),
        y_raw=df["yield_t_ha"].to_numpy(dtype=np.float32),
        y_z=df["target_within_crop_z"].to_numpy(dtype=np.float32),
        split=split,
    )
    df.to_parquet(out_meta, index=False)

    artifacts = {
        "n_total": int(len(df)),
        "n_unique_spatial_patches": int(len(patches_norm)),
        "patch_shape": list(patches_norm.shape[1:]),
        "split_counts": {k: int((split == k).sum()) for k in ("train", "val", "test")},
        "spatial_channels": SPATIAL_CHANNEL_NAMES,
        "context_features": ctx_cols,
        "crop_vocab": crop_vocab,
        "district_vocab": district_vocab,
        "season_vocab": season_vocab,
        "global_train_mean_log_yield": global_mean_log,
        "scalers": {
            "patch_median": p_med.tolist(),
            "patch_mean": p_mean.tolist(),
            "patch_std": p_std.tolist(),
            "ctx_median": ctx_med.tolist(),
            "ctx_mean": ctx_mean.tolist(),
            "ctx_std": ctx_std.tolist(),
        },
    }
    out_artifacts.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    logger.info(
        "Prepared spatial CNN dataset %s: train=%d, val=%d, test=%d | unique patches=%s | ctx=%s",
        out_npz,
        artifacts["split_counts"]["train"],
        artifacts["split_counts"]["val"],
        artifacts["split_counts"]["test"],
        patches_norm.shape,
        x_ctx.shape,
    )
    return out_npz, out_meta


if __name__ == "__main__":
    prepare_deep_learning_dataset()

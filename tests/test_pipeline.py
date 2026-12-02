"""Automated unit tests using synthetic fixtures (never used for scientific reporting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from captum.attr import IntegratedGradients
from src.crop_discovery.discover import parse_apy_start_year, standardize_crop_name
from src.data_acquisition.boundaries_downloader import standardize_district_name
from src.data_acquisition.modis_downloader import (
    decode_mod11a2_clear_sky_count,
    decode_mod11a2_quality,
    decode_mod13q1_quality,
)
from src.evaluation.evaluate import _WrappedCNNForIG
from src.features.seasonal_features import resample_sequence_to_length
from src.models.dataset import (
    KarnatakaSpatialCNNDataset,
    _extract_district_patch,
    _fit_impute_and_standardize_2d,
    _fit_impute_and_standardize_patches,
)
from src.models.multimodal_net import MultimodalSpatialCNN
from src.preprocessing.environmental_preprocessor import _date_to_semi_month_step
from src.training.trainer import _regression_metrics


def test_district_and_crop_standardization() -> None:
    assert standardize_district_name("Belgaum") == "Belagavi"
    assert standardize_district_name("Ramanagara") == "Bengaluru South"
    assert standardize_district_name("Gulbarga") == "Kalaburagi"
    assert standardize_district_name("BELLARY") == "Ballari"

    assert standardize_crop_name("Atcanut (Raw)") == "Arecanut (Raw)"
    assert standardize_crop_name("Rapeseed &Mustard") == "Rapeseed & Mustard"
    assert standardize_crop_name("Cotton(Lint)") == "Cotton (Lint)"
    assert parse_apy_start_year("2019-2020") == 2019


def test_modis_quality_decoding_and_bitmask() -> None:
    vi_qc = np.array([[0b00, 0b01, 0b10, 0b11]], dtype=np.uint16)
    pix_rel = np.array([[0, 1, 0, 3]], dtype=np.int8)
    mask13 = decode_mod13q1_quality(vi_qc, pix_rel)
    assert mask13.tolist() == [[True, True, False, False]]

    qc_11 = np.array([[0b00, 0b01, 0b10, 0b11]], dtype=np.uint8)
    mask11 = decode_mod11a2_quality(qc_11)
    assert mask11.tolist() == [[True, True, False, False]]

    cs = np.array([0b00000000, 0b00001111, 0b10101010, 0b11111111], dtype=np.uint8)
    counts = decode_mod11a2_clear_sky_count(cs)
    assert counts.tolist() == [0.0, 4.0, 4.0, 8.0]


def test_agricultural_year_semi_month_mapping() -> None:
    dates = pd.Series(["2020-06-05", "2020-06-20", "2020-11-25", "2021-01-10", "2021-05-20"])
    ag_yr, sm_idx = _date_to_semi_month_step(dates)
    assert ag_yr.tolist() == [2020, 2020, 2020, 2020, 2020]
    assert sm_idx.tolist() == [0, 1, 11, 14, 23]


def test_sequence_resampling() -> None:
    seq_10 = np.arange(30, dtype=np.float32).reshape(10, 3)
    out_12 = resample_sequence_to_length(seq_10, target_len=12)
    assert out_12.shape == (12, 3)
    assert np.isfinite(out_12).all()


def test_spatial_patch_extraction_and_leak_free_scaling() -> None:
    grid_6 = np.ones((6, 40, 40), dtype=np.float32)
    crop_2 = np.full((40, 40), 0.5, dtype=np.float32)
    dist_2 = np.zeros((40, 40), dtype=np.int32)
    dist_2[10:20, 10:20] = 3

    p = _extract_district_patch(grid_6, crop_2, dist_2, d_id=3, patch_size=16)
    assert p.shape == (8, 16, 16)
    assert p[7].sum() == 100.0  # 10x10 district mask inside 16x16 patch

    patches = np.ones((3, 8, 16, 16), dtype=np.float32)
    patches[2, :7, :, :] = 999.0  # held-out test patch extreme value
    tr_mask = np.array([True, True, False])
    normed, _, mean, std = _fit_impute_and_standardize_patches(patches, tr_mask)
    assert np.allclose(mean[:7], 1.0)
    assert np.allclose(normed[0, :7], 0.0)
    assert np.allclose(normed[2, 7], patches[2, 7])  # binary mask untouched

    arr_2d = np.array([[1.0, 2.0], [3.0, 4.0], [1000.0, -1000.0]], dtype=np.float32)
    scaled, _, mean2, std2 = _fit_impute_and_standardize_2d(arr_2d, np.array([True, True, False]))
    assert np.allclose(mean2, [2.0, 3.0])
    assert np.allclose(std2, [1.0, 1.0])


def test_multimodal_spatial_cnn_and_ablation() -> None:
    bs = 4
    x_img = torch.randn(bs, 8, 48, 48)
    x_ctx = torch.randn(bs, 27)
    crop = torch.randint(0, 10, (bs,))
    dist = torch.randint(0, 10, (bs,))
    seas = torch.randint(0, 4, (bs,))
    base = torch.ones(bs)
    scale = torch.ones(bs) * 0.5

    for mode in ("full", "spatial_cnn_only", "context_only"):
        net = MultimodalSpatialCNN(
            img_channels=8,
            context_dim=27,
            n_crops=10,
            n_districts=10,
            n_seasons=4,
            base_channels=8,
            cnn_out_dim=16,
            context_hidden_dim=16,
            fusion_hidden_dim=16,
            modality_mode=mode,
        )
        out = net(x_img, x_ctx, crop, dist, seas, base, scale)
        assert out["pred_z"].shape == (bs,)
        assert out["pred_log_yield"].shape == (bs,)
        assert out["modality_gates"].shape == (bs, 2)
        assert torch.allclose(out["modality_gates"].sum(dim=-1), torch.ones(bs), atol=1e-4)
        loss = out["pred_z"].pow(2).mean()
        loss.backward()


def test_dataset_and_metrics() -> None:
    patches = np.zeros((2, 8, 48, 48), dtype=np.float32)
    ds = KarnatakaSpatialCNNDataset(
        patches=patches,
        patch_idx=np.array([0, 1, 0, 1, 0]),
        x_ctx=np.zeros((5, 27), dtype=np.float32),
        crop_idx=np.zeros(5, dtype=np.int64),
        district_idx=np.zeros(5, dtype=np.int64),
        season_idx=np.zeros(5, dtype=np.int64),
        baseline_log=np.ones(5, dtype=np.float32),
        crop_scale=np.ones(5, dtype=np.float32),
        y_log=np.ones(5, dtype=np.float32),
        y_raw=np.ones(5, dtype=np.float32),
    )
    assert len(ds) == 5
    assert ds[0]["x_img"].shape == (8, 48, 48)

    m = _regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert m["mae"] == 0.0 and m["rmse"] == 0.0 and m["r2"] == 1.0


def test_captum_integrated_gradients_wrapper_batch_expansion() -> None:
    bs = 4
    net = MultimodalSpatialCNN(
        img_channels=8,
        context_dim=27,
        n_crops=10,
        n_districts=10,
        n_seasons=4,
        base_channels=8,
        cnn_out_dim=16,
        context_hidden_dim=16,
        fusion_hidden_dim=16,
    )
    net.eval()
    wrapped = _WrappedCNNForIG(net)
    ig = IntegratedGradients(wrapped)
    x_img = torch.randn(bs, 8, 48, 48)
    x_ctx = torch.randn(bs, 27)
    crop = torch.randint(0, 10, (bs,))
    dist = torch.randint(0, 10, (bs,))
    seas = torch.randint(0, 4, (bs,))
    base = torch.ones(bs)
    scale = torch.ones(bs) * 0.5
    attr_img, attr_ctx = ig.attribute(
        inputs=(x_img, x_ctx),
        baselines=(torch.zeros_like(x_img), torch.zeros_like(x_ctx)),
        additional_forward_args=(crop, dist, seas, base, scale),
        n_steps=4,
    )
    assert attr_img.shape == x_img.shape
    assert attr_ctx.shape == x_ctx.shape

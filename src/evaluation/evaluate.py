"""Evaluation, subgroup diagnostics, and Captum Integrated Gradients for MultimodalSpatialCNN."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from captum.attr import IntegratedGradients

from src.models.dataset import SPATIAL_CHANNEL_NAMES
from src.models.multimodal_net import MultimodalSpatialCNN
from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


class _WrappedCNNForIG(torch.nn.Module):
    """Exposes continuous spatial patch and context tensors to Captum IntegratedGradients."""

    def __init__(self, base_model: MultimodalSpatialCNN) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(
        self,
        x_img: torch.Tensor,
        x_ctx: torch.Tensor,
        crop_idx: torch.Tensor,
        district_idx: torch.Tensor,
        season_idx: torch.Tensor,
        baseline_log: torch.Tensor,
        crop_scale: torch.Tensor,
    ) -> torch.Tensor:
        out = self.base_model(
            x_img,
            x_ctx,
            crop_idx,
            district_idx,
            season_idx,
            baseline_log,
            crop_scale,
        )
        return out["pred_z"]


def run_evaluation_and_interpretation() -> Path:
    """Compute test/subgroup metrics, spatial Integrated Gradients saliency, and evaluation plots."""
    cfg = load_all_configs()
    processed_dir = resolve_path(cfg["settings"]["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["settings"]["paths"]["models_dir"])
    eval_dir = resolve_path(cfg["settings"]["paths"]["model_eval_dir"])
    fig_dir = resolve_path(cfg["settings"]["paths"]["figures_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(processed_dir / "dl_metadata.parquet")
    npz_data = np.load(processed_dir / "dl_dataset.npz", allow_pickle=False)
    artifacts = json.loads((processed_dir / "dl_preprocessing_artifacts.json").read_text(encoding="utf-8"))
    out_npz = np.load(eval_dir / "best_model_outputs.npz")
    ckpt = torch.load(models_dir / "best_multimodal_cnn.pt", map_location="cpu", weights_only=False)

    test_meta = meta[meta["split"] == "test"].copy().reset_index(drop=True)
    test_meta["pred_z"] = out_npz["test_pred_z"]
    test_meta["true_z"] = out_npz["test_true_z"]
    test_meta["pred_log_yield"] = out_npz["test_pred_log"]
    test_meta["pred_yield_t_ha"] = np.clip(np.expm1(test_meta["pred_log_yield"]), 0.0, None)
    test_meta["baseline_yield_t_ha"] = np.clip(np.expm1(test_meta["baseline_log_yield"]), 0.0, None)
    test_meta["residual_log"] = test_meta["pred_log_yield"] - test_meta["log_yield"]
    test_meta["residual_raw_t_ha"] = test_meta["pred_yield_t_ha"] - test_meta["yield_t_ha"]
    test_meta["gate_spatial_cnn"] = out_npz["test_gates"][:, 0]
    test_meta["gate_context_mlp"] = out_npz["test_gates"][:, 1]
    test_meta.to_csv(eval_dir / "test_predictions.csv", index=False)

    cnn_log = _metrics(test_meta["log_yield"].to_numpy(), test_meta["pred_log_yield"].to_numpy())
    base_log = _metrics(test_meta["log_yield"].to_numpy(), test_meta["baseline_log_yield"].to_numpy())
    cnn_raw = _metrics(test_meta["yield_t_ha"].to_numpy(), test_meta["pred_yield_t_ha"].to_numpy())
    base_raw = _metrics(test_meta["yield_t_ha"].to_numpy(), test_meta["baseline_yield_t_ha"].to_numpy())
    cnn_z = _metrics(test_meta["true_z"].to_numpy(), test_meta["pred_z"].to_numpy())
    base_z = _metrics(test_meta["true_z"].to_numpy(), np.zeros(len(test_meta), dtype=np.float32))

    from scipy.stats import pearsonr, spearmanr

    z_pearson_r = float(pearsonr(test_meta["true_z"], test_meta["pred_z"]).statistic)
    z_spearman_rho = float(spearmanr(test_meta["true_z"], test_meta["pred_z"]).statistic)
    true_z_yr_dm = test_meta["true_z"] - test_meta.groupby("start_year")["true_z"].transform("mean")
    pred_z_yr_dm = test_meta["pred_z"] - test_meta.groupby("start_year")["pred_z"].transform("mean")
    z_within_year_pearson_r = float(pearsonr(true_z_yr_dm, pred_z_yr_dm).statistic)

    crop_rows = []
    for crop, g in test_meta.groupby("crop_std"):
        if len(g) < 10:
            continue
        m_raw = _metrics(g["yield_t_ha"].to_numpy(), g["pred_yield_t_ha"].to_numpy())
        m_b_raw = _metrics(g["yield_t_ha"].to_numpy(), g["baseline_yield_t_ha"].to_numpy())
        m_z = _metrics(g["true_z"].to_numpy(), g["pred_z"].to_numpy())
        crop_rows.append(
            {
                "crop_std": crop,
                "n_test": int(len(g)),
                "cnn_raw_mae": round(m_raw["mae"], 4),
                "baseline_raw_mae": round(m_b_raw["mae"], 4),
                "cnn_raw_rmse": round(m_raw["rmse"], 4),
                "cnn_raw_r2": round(m_raw["r2"], 4),
                "cnn_z_r2": round(m_z["r2"], 4),
                "mean_gate_spatial_cnn": round(float(g["gate_spatial_cnn"].mean()), 4),
                "mean_gate_context_mlp": round(float(g["gate_context_mlp"].mean()), 4),
            }
        )
    pd.DataFrame(crop_rows).sort_values("n_test", ascending=False).to_csv(eval_dir / "crop_wise_test_metrics.csv", index=False)

    season_rows = []
    for s, g in test_meta.groupby("season_std"):
        m_log = _metrics(g["log_yield"].to_numpy(), g["pred_log_yield"].to_numpy())
        m_z = _metrics(g["true_z"].to_numpy(), g["pred_z"].to_numpy())
        season_rows.append({"season_std": s, "n_test": int(len(g)), "log_mae": round(m_log["mae"], 4), "log_r2": round(m_log["r2"], 4), "z_r2": round(m_z["r2"], 4)})
    pd.DataFrame(season_rows).to_csv(eval_dir / "season_wise_test_metrics.csv", index=False)

    dist_rows = []
    for d, g in test_meta.groupby("district_std"):
        m_log = _metrics(g["log_yield"].to_numpy(), g["pred_log_yield"].to_numpy())
        m_z = _metrics(g["true_z"].to_numpy(), g["pred_z"].to_numpy())
        dist_rows.append({"district_std": d, "n_test": int(len(g)), "log_mae": round(m_log["mae"], 4), "log_r2": round(m_log["r2"], 4), "z_r2": round(m_z["r2"], 4)})
    pd.DataFrame(dist_rows).sort_values("z_r2", ascending=False).to_csv(eval_dir / "district_wise_test_metrics.csv", index=False)

    year_rows = []
    for y, g in test_meta.groupby("start_year"):
        m_log = _metrics(g["log_yield"].to_numpy(), g["pred_log_yield"].to_numpy())
        m_z = _metrics(g["true_z"].to_numpy(), g["pred_z"].to_numpy())
        year_rows.append({"start_year": int(y), "n_test": int(len(g)), "log_mae": round(m_log["mae"], 4), "log_r2": round(m_log["r2"], 4), "z_r2": round(m_z["r2"], 4)})
    pd.DataFrame(year_rows).to_csv(eval_dir / "year_wise_test_metrics.csv", index=False)

    # Captum Integrated Gradients over spatial Conv2d patches and context features
    p = ckpt["model_params"]
    model = MultimodalSpatialCNN(
        img_channels=npz_data["patches"].shape[1],
        context_dim=npz_data["x_ctx"].shape[1],
        n_crops=len(artifacts["crop_vocab"]),
        n_districts=len(artifacts["district_vocab"]),
        n_seasons=len(artifacts["season_vocab"]),
        base_channels=int(p["base_channels"]),
        cnn_out_dim=int(p["cnn_out_dim"]),
        context_hidden_dim=int(p.get("context_hidden_dim", 96)),
        fusion_hidden_dim=int(p.get("fusion_hidden_dim", 96)),
        dropout=float(p["dropout"]),
        emb_crop=int(p.get("embedding_dim_crop", 16)),
        emb_district=int(p.get("embedding_dim_district", 12)),
        emb_season=int(p.get("embedding_dim_season", 4)),
        modality_mode="full",
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_mask = npz_data["split"] == "test"
    n_ig = min(256, int(test_mask.sum()))
    rng = np.random.default_rng(42)
    ig_idx = rng.choice(int(test_mask.sum()), size=n_ig, replace=False)

    test_p_idx = npz_data["patch_idx"][test_mask][ig_idx]
    x_img_t = torch.from_numpy(npz_data["patches"][test_p_idx].astype(np.float32))
    x_ctx_t = torch.from_numpy(npz_data["x_ctx"][test_mask][ig_idx].astype(np.float32))
    c_t = torch.from_numpy(npz_data["crop_idx"][test_mask][ig_idx])
    d_t = torch.from_numpy(npz_data["district_idx"][test_mask][ig_idx])
    s_t = torch.from_numpy(npz_data["season_idx"][test_mask][ig_idx])
    b_t = torch.from_numpy(npz_data["baseline_log"][test_mask][ig_idx])
    sc_t = torch.from_numpy(npz_data["crop_scale"][test_mask][ig_idx])

    wrapped = _WrappedCNNForIG(model)
    ig = IntegratedGradients(wrapped)
    attr_img, attr_ctx = ig.attribute(
        inputs=(x_img_t, x_ctx_t),
        baselines=(torch.zeros_like(x_img_t), torch.zeros_like(x_ctx_t)),
        additional_forward_args=(c_t, d_t, s_t, b_t, sc_t),
        n_steps=20,
        internal_batch_size=128,
    )

    img_ch_imp = attr_img.abs().mean(dim=(0, 2, 3)).detach().numpy()
    ctx_imp = attr_ctx.abs().mean(dim=0).detach().numpy()
    mean_spatial_saliency = attr_img.abs().mean(dim=(0, 1)).detach().numpy()  # (H, W)

    ig_rows: List[dict] = []
    for name, val in zip(SPATIAL_CHANNEL_NAMES, img_ch_imp):
        ig_rows.append({"modality": "2D Spatial Patch (Conv2D)", "feature": f"patch_{name}", "mean_abs_ig": float(val)})
    for name, val in zip(artifacts["context_features"], ctx_imp):
        ig_rows.append({"modality": "Weather/Soil/Summary Context", "feature": name, "mean_abs_ig": float(val)})
    ig_df = pd.DataFrame(ig_rows).sort_values("mean_abs_ig", ascending=False).reset_index(drop=True)
    ig_df.to_csv(eval_dir / "integrated_gradients_importance.csv", index=False)

    # Diagnostic & interpretation plots
    sns.set_theme(style="whitegrid")

    hist = pd.read_csv(eval_dir / "training_history.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(hist["epoch"], hist["train_loss"], label="Train Huber Loss", linewidth=2)
    ax.plot(hist["epoch"], hist["val_loss"], label="Validation Huber Loss", linewidth=2)
    ax.axvline(ckpt["best_epoch"], color="crimson", linestyle="--", label=f"Best Epoch ({ckpt['best_epoch']})")
    ax.set_title("MultimodalSpatialCNN Training vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss (Standardized Log-Yield Anomaly)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "cnn_training_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(test_meta["log_yield"], test_meta["pred_log_yield"], alpha=0.25, s=12, color="#1b6ca8")
    lims = [min(test_meta["log_yield"].min(), test_meta["pred_log_yield"].min()), max(test_meta["log_yield"].max(), test_meta["pred_log_yield"].max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="1:1 Reference")
    axes[0].set_title(f"Test Actual vs Predicted log1p(Yield) (R2={cnn_log['r2']:.3f})")
    axes[0].set_xlabel("Actual log1p(Yield [t/ha])")
    axes[0].set_ylabel("Predicted log1p(Yield [t/ha])")
    axes[0].legend()
    sns.histplot(test_meta["residual_log"], bins=45, kde=True, ax=axes[1], color="#2a9d8f")
    axes[1].axvline(0.0, color="crimson", linestyle="--")
    axes[1].set_title("Test Residual Distribution (Predicted - Actual log1p Yield)")
    axes[1].set_xlabel("Residual [log1p(t/ha)]")
    fig.tight_layout()
    fig.savefig(fig_dir / "cnn_actual_vs_predicted_and_residuals.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    top_ig = ig_df.head(15).iloc[::-1]
    sns.barplot(data=top_ig, y="feature", x="mean_abs_ig", hue="modality", dodge=False, ax=axes[0])
    axes[0].set_title("Top-15 Integrated Gradients Feature Attributions (CNN)")
    axes[0].set_xlabel("Mean |Integrated Gradient|")
    axes[0].set_ylabel("")
    im = axes[1].imshow(mean_spatial_saliency, cmap="magma")
    axes[1].set_title("Mean Spatial Saliency Across 48x48 District Patch")
    axes[1].set_xlabel("Patch X (~1.85 km/px)")
    axes[1].set_ylabel("Patch Y (~1.85 km/px)")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "cnn_interpretability_ig_and_saliency.png", dpi=180)
    plt.close(fig)

    exp_df = pd.read_csv(eval_dir / "cnn_experiments_summary.csv")
    best_full_name = exp_df.loc[exp_df["modality_mode"] == "full"].sort_values("val_loss").iloc[0]["experiment"]
    ab_df = exp_df[
        (exp_df["experiment"] == best_full_name) | exp_df["experiment"].str.startswith(f"{best_full_name}_")
    ].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.barplot(data=ab_df, x="modality_mode", y="test_z_r2", hue="modality_mode", legend=False, ax=ax)
    ax.axhline(base_z["r2"], color="crimson", linestyle="--", linewidth=1.2, label=f"Train Baseline (pred_z=0): {base_z['r2']:.3f}")
    ax.set_title(f"CNN Modality Ablation ({best_full_name}, Test 2020-2022)")
    ax.set_xlabel("Modality Configuration")
    ax.set_ylabel("Within-Crop Yield Anomaly Test R2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "cnn_modality_ablation.png", dpi=180)
    plt.close(fig)

    crop_eval_df = pd.DataFrame(crop_rows)
    overall_summary = {
        "architecture": "MultimodalSpatialCNN (PyTorch Conv2d + Context MLP)",
        "best_experiment": str(best_full_name),
        "n_test_samples": int(len(test_meta)),
        "test_years": sorted(test_meta["start_year"].unique().tolist()),
        "cnn_model_log_yield_metrics": cnn_log,
        "train_crop_season_baseline_log_yield_metrics": base_log,
        "cnn_model_within_crop_z_metrics": cnn_z,
        "train_crop_season_baseline_within_crop_z_metrics": base_z,
        "within_crop_z_correlations": {
            "pearson_r": round(z_pearson_r, 4),
            "spearman_rho": round(z_spearman_rho, 4),
            "year_demeaned_pearson_r": round(z_within_year_pearson_r, 4),
        },
        "crops_evaluated_n_ge_10": int(len(crop_eval_df)),
        "crops_beating_baseline_mae_count": int((crop_eval_df["cnn_raw_mae"] < crop_eval_df["baseline_raw_mae"]).sum()),
        "crops_positive_z_r2_count": int((crop_eval_df["cnn_z_r2"] > 0).sum()),
        "cnn_model_raw_yield_metrics_t_ha": cnn_raw,
        "train_crop_season_baseline_raw_yield_metrics_t_ha": base_raw,
        "mean_modality_gates": {
            "spatial_cnn_branch": round(float(test_meta["gate_spatial_cnn"].mean()), 4),
            "context_mlp_branch": round(float(test_meta["gate_context_mlp"].mean()), 4),
        },
        "top_5_integrated_gradients": ig_df.head(5).to_dict(orient="records"),
    }
    out_summary = eval_dir / "evaluation_summary.json"
    out_summary.write_text(json.dumps(overall_summary, indent=2), encoding="utf-8")
    logger.info("CNN evaluation & interpretation complete; summary written to %s", out_summary)
    return out_summary


if __name__ == "__main__":
    run_evaluation_and_interpretation()

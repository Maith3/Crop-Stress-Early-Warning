"""PyTorch CNN training, hyperparameter tuning, and modality ablation runner."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.dataset import KarnatakaSpatialCNNDataset
from src.models.multimodal_net import MultimodalSpatialCNN
from src.utils.config import load_all_configs, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _make_loaders(npz_data, batch_size: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    splits = npz_data["split"]
    patches = npz_data["patches"]
    loaders = []
    for sp, shuffle in [("train", True), ("val", False), ("test", False)]:
        m = splits == sp
        ds = KarnatakaSpatialCNNDataset(
            patches=patches,
            patch_idx=npz_data["patch_idx"][m],
            x_ctx=npz_data["x_ctx"][m],
            crop_idx=npz_data["crop_idx"][m],
            district_idx=npz_data["district_idx"][m],
            season_idx=npz_data["season_idx"][m],
            baseline_log=npz_data["baseline_log"][m],
            crop_scale=npz_data["crop_scale"][m],
            y_log=npz_data["y_log"][m],
            y_raw=npz_data["y_raw"][m],
        )
        loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0))
    return loaders[0], loaders[1], loaders[2]


def _evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, Dict[str, np.ndarray]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    preds_z, preds_log, trues_z, trues_log, trues_raw, base_log, gates = [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            b = {k: v.to(device) for k, v in batch.items()}
            out = model(
                b["x_img"], b["x_ctx"],
                b["crop_idx"], b["district_idx"], b["season_idx"],
                b["baseline_log"], b["crop_scale"],
            )
            true_z = (b["y_log"] - b["baseline_log"]) / b["crop_scale"]
            loss = criterion(out["pred_z"], true_z)
            bs = len(true_z)
            total_loss += float(loss.item()) * bs
            total_n += bs

            preds_z.append(out["pred_z"].cpu().numpy())
            preds_log.append(out["pred_log_yield"].cpu().numpy())
            trues_z.append(true_z.cpu().numpy())
            trues_log.append(b["y_log"].cpu().numpy())
            trues_raw.append(b["y_raw"].cpu().numpy())
            base_log.append(b["baseline_log"].cpu().numpy())
            gates.append(out["modality_gates"].cpu().numpy())

    return total_loss / max(total_n, 1), {
        "pred_z": np.concatenate(preds_z),
        "pred_log": np.concatenate(preds_log),
        "true_z": np.concatenate(trues_z),
        "true_log": np.concatenate(trues_log),
        "true_raw": np.concatenate(trues_raw),
        "base_log": np.concatenate(base_log),
        "gates": np.concatenate(gates),
    }


def train_single_experiment(
    name: str,
    npz_data,
    artifacts: dict,
    model_params: dict,
    train_cfg: dict,
    modality_mode: str = "full",
    seed: int = 42,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = _make_loaders(npz_data, int(train_cfg["batch_size"]))

    model = MultimodalSpatialCNN(
        img_channels=npz_data["patches"].shape[1],
        context_dim=npz_data["x_ctx"].shape[1],
        n_crops=len(artifacts["crop_vocab"]),
        n_districts=len(artifacts["district_vocab"]),
        n_seasons=len(artifacts["season_vocab"]),
        base_channels=int(model_params["base_channels"]),
        cnn_out_dim=int(model_params["cnn_out_dim"]),
        context_hidden_dim=int(model_params.get("context_hidden_dim", 96)),
        fusion_hidden_dim=int(model_params.get("fusion_hidden_dim", 96)),
        dropout=float(model_params["dropout"]),
        emb_crop=int(model_params.get("embedding_dim_crop", 16)),
        emb_district=int(model_params.get("embedding_dim_district", 12)),
        emb_season=int(model_params.get("embedding_dim_season", 4)),
        modality_mode=modality_mode,
    ).to(device)

    criterion = nn.HuberLoss(delta=float(train_cfg.get("huber_delta", 1.0)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_params["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_cfg["lr_scheduler_factor"]),
        patience=int(train_cfg["lr_scheduler_patience"]),
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = int(train_cfg["early_stopping_patience"])
    epochs_no_improve = 0
    history: List[dict] = []

    for epoch in range(1, int(train_cfg["max_epochs"]) + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in train_loader:
            b = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(
                b["x_img"], b["x_ctx"],
                b["crop_idx"], b["district_idx"], b["season_idx"],
                b["baseline_log"], b["crop_scale"],
            )
            true_z = (b["y_log"] - b["baseline_log"]) / b["crop_scale"]
            loss = criterion(out["pred_z"], true_z)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
            optimizer.step()
            bs = len(true_z)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, val_out = _evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        val_m = _regression_metrics(val_out["true_z"], val_out["pred_z"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_z_r2": round(val_m["r2"], 4),
                "val_z_rmse": round(val_m["rmse"], 4),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    _, val_best = _evaluate_loader(model, val_loader, criterion, device)
    _, test_best = _evaluate_loader(model, test_loader, criterion, device)

    val_log_m = _regression_metrics(val_best["true_log"], val_best["pred_log"])
    test_log_m = _regression_metrics(test_best["true_log"], test_best["pred_log"])
    val_z_m = _regression_metrics(val_best["true_z"], val_best["pred_z"])
    test_z_m = _regression_metrics(test_best["true_z"], test_best["pred_z"])

    pred_raw_test = np.clip(np.expm1(test_best["pred_log"]), a_min=0.0, a_max=None)
    test_raw_m = _regression_metrics(test_best["true_raw"], pred_raw_test)

    logger.info(
        "[%s | %s] best_ep=%d | val_z_R2=%.4f | test_z_R2=%.4f | test_log_R2=%.4f | test_raw_MAE=%.4f",
        name,
        modality_mode,
        best_epoch,
        val_z_m["r2"],
        test_z_m["r2"],
        test_log_m["r2"],
        test_raw_m["mae"],
    )

    return {
        "name": name,
        "modality_mode": modality_mode,
        "params": model_params,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "val_z_metrics": val_z_m,
        "test_z_metrics": test_z_m,
        "val_log_metrics": val_log_m,
        "test_log_metrics": test_log_m,
        "test_raw_metrics": test_raw_m,
        "history": history,
        "state_dict": best_state,
        "test_outputs": test_best,
        "val_outputs": val_best,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def run_training_and_ablation() -> Path:
    """Tune MultimodalSpatialCNN hyperparameters and run spatial vs context modality ablation."""
    cfg = load_all_configs()
    seed = int(cfg["settings"]["project"]["random_seed"])
    processed_dir = resolve_path(cfg["settings"]["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["settings"]["paths"]["models_dir"])
    eval_dir = resolve_path(cfg["settings"]["paths"]["model_eval_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    npz_data = np.load(processed_dir / "dl_dataset.npz", allow_pickle=False)
    artifacts = json.loads((processed_dir / "dl_preprocessing_artifacts.json").read_text(encoding="utf-8"))
    arch_cfg = cfg["model"]["architecture"]
    train_cfg = cfg["model"]["training"]
    hp_cfg = cfg["model"]["hyperparameter_search"]

    candidates = hp_cfg["configs"] if hp_cfg.get("enabled", True) else [
        {
            "name": "default_spatial_cnn",
            "base_channels": arch_cfg["base_channels"],
            "cnn_out_dim": arch_cfg["cnn_out_dim"],
            "dropout": arch_cfg["dropout"],
            "learning_rate": train_cfg["learning_rate"],
        }
    ]

    hp_results = []
    best_exp = None
    for cand in candidates:
        merged_params = {**arch_cfg, **cand}
        res = train_single_experiment(
            name=cand["name"],
            npz_data=npz_data,
            artifacts=artifacts,
            model_params=merged_params,
            train_cfg=train_cfg,
            modality_mode="full",
            seed=seed,
        )
        hp_results.append(res)
        if best_exp is None or res["best_val_loss"] < best_exp["best_val_loss"]:
            best_exp = res

    ckpt_path = models_dir / "best_multimodal_cnn.pt"
    torch.save(
        {
            "model_state_dict": best_exp["state_dict"],
            "model_params": best_exp["params"],
            "best_epoch": best_exp["best_epoch"],
            "n_parameters": best_exp["n_parameters"],
            "artifacts_summary": {
                "n_crops": len(artifacts["crop_vocab"]),
                "n_districts": len(artifacts["district_vocab"]),
                "n_seasons": len(artifacts["season_vocab"]),
                "spatial_channels": artifacts["spatial_channels"],
                "context_features": artifacts["context_features"],
            },
        },
        ckpt_path,
    )
    pd.DataFrame(best_exp["history"]).to_csv(eval_dir / "training_history.csv", index=False)

    ablation_results = [best_exp]
    for mode in ["spatial_cnn_only", "context_only"]:
        ab_res = train_single_experiment(
            name=f"{best_exp['name']}_{mode}",
            npz_data=npz_data,
            artifacts=artifacts,
            model_params=best_exp["params"],
            train_cfg=train_cfg,
            modality_mode=mode,
            seed=seed,
        )
        ablation_results.append(ab_res)

    summary_rows = []
    for r in hp_results + ablation_results[1:]:
        summary_rows.append(
            {
                "experiment": r["name"],
                "modality_mode": r["modality_mode"],
                "base_channels": r["params"]["base_channels"],
                "cnn_out_dim": r["params"]["cnn_out_dim"],
                "dropout": r["params"]["dropout"],
                "lr": r["params"]["learning_rate"],
                "n_parameters": r["n_parameters"],
                "best_epoch": r["best_epoch"],
                "val_loss": round(r["best_val_loss"], 5),
                "val_z_r2": round(r["val_z_metrics"]["r2"], 4),
                "test_z_r2": round(r["test_z_metrics"]["r2"], 4),
                "test_z_rmse": round(r["test_z_metrics"]["rmse"], 4),
                "test_log_mae": round(r["test_log_metrics"]["mae"], 4),
                "test_log_rmse": round(r["test_log_metrics"]["rmse"], 4),
                "test_log_r2": round(r["test_log_metrics"]["r2"], 4),
                "test_raw_mae_t_ha": round(r["test_raw_metrics"]["mae"], 4),
                "test_raw_rmse_t_ha": round(r["test_raw_metrics"]["rmse"], 4),
                "test_raw_r2": round(r["test_raw_metrics"]["r2"], 4),
            }
        )
    pd.DataFrame(summary_rows).to_csv(eval_dir / "cnn_experiments_summary.csv", index=False)

    np.savez_compressed(
        eval_dir / "best_model_outputs.npz",
        **{f"test_{k}": v for k, v in best_exp["test_outputs"].items()},
        **{f"val_{k}": v for k, v in best_exp["val_outputs"].items()},
    )
    logger.info("Saved best PyTorch CNN checkpoint to %s and experiment metrics to %s", ckpt_path, eval_dir)
    return ckpt_path


if __name__ == "__main__":
    run_training_and_ablation()

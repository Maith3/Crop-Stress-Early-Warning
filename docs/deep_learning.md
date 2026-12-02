# Deep Learning Implementation, Training, Evaluation & Interpretation

## 1. PyTorch Model Formulation (`MultimodalSpatialCNN`)

The sole deep-learning model in this study is `MultimodalSpatialCNN` (`src/models/multimodal_net.py`), implemented with built-in PyTorch modules (`nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU`, `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`, `nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, `nn.Dropout`, `nn.HuberLoss`, `torch.optim.AdamW`, `ReduceLROnPlateau`, and `DataLoader`).

No recurrent networks (`LSTM`, `GRU`, `CNN-LSTM`), `Transformer` architectures, or traditional machine-learning algorithms are implemented.

### Spatial & Context Input Representations (`src/models/dataset.py`)
- **2D Geospatial Patch Branch (`SpatialPatchCNN`)**: Genuine `(8, 48, 48)` spatial patches centered on each Karnataka district (`~89 km × 89 km` at `~1.85 km` MODIS COG resolution; `2,655` unique district × year × season patches extracted from the `(92, 6, 426, 419)` statewide raster grid):
  1. `ndvi_mean` (MOD13Q1)
  2. `evi_mean` (MOD13Q1)
  3. `ndvi_anomaly` (pixel deviation from 2000–2016 training seasonal climatology)
  4. `lst_day_c` (MOD11A2 °C)
  5. `lst_night_c` (MOD11A2 °C)
  6. `lst_day_anomaly_c` (pixel deviation from 2000–2016 training seasonal climatology)
  7. `worldcover_cropland_frac` (static 2021 ESA WorldCover `class == 40` cropland fraction)
  8. `district_mask` (binary `{0, 1}` mask identifying the target district)
- **Weather, Soil & Crop Context Branch (`context_mlp`)**: Concatenates `27` standardized numerical hydro-meteorological, soil-wetness (`GWETTOP`/`GWETROOT`), radiation, VPD, FAO-56 ET₀, and summary satellite indicators with learned entity embeddings for `crop_std` (`40` qualified crops + `<UNK>`), `district_std` (`30` districts + `<UNK>`), and `season_std` (`4` seasons + `<UNK>`).
- **Target Transformation & Reconstruction**:
  $$z = \frac{\log(1 + \text{yield}) - \mu_{\text{train}}(\text{crop}, \text{season})}{\sigma_{\text{train}}(\text{crop}, \text{season})}, \qquad \widehat{\log(1 + \text{yield})} = \mu_{\text{train}}(\text{crop}, \text{season}) + \sigma_{\text{train}}(\text{crop}, \text{season}) \cdot \hat{z}$$

### Leak-Free Temporal Splits
- **Training (`2000–2016`)**: `19,067` rows (`target_within_crop_z` mean `0.0000`, std `0.9741`, mean `log1p(yield)` `0.9976`).
- **Validation (`2017–2019`)**: `3,974` rows (`target_within_crop_z` mean `+0.5753`, std `1.1155`, mean `log1p(yield)` `1.1130`).
- **Test (`2020–2022`)**: `4,549` rows (`target_within_crop_z` mean `+0.7585`, std `1.2932`, mean `log1p(yield)` `1.1120`).

All patch medians/means/stds (channels `0..6`), context feature medians/means/stds, `crop × season` baselines, and vocabularies are fitted **strictly on training rows (`start_year <= 2016`)**.

---

## 2. Hyperparameter Tuning & Modality Ablation Results

Three hyperparameter configurations (`compact_cnn`, `balanced_spatial_cnn`, `regularized_spatial_cnn`) and two modality ablations (`spatial_cnn_only`, `context_only`) on the best architecture were trained with Huber loss (`delta = 1.0`), `batch_size = 128`, `weight_decay = 5e-4`, `early_stopping_patience = 8`, and `max_epochs = 40` (`reports/model_evaluation/cnn_experiments_summary.csv`):

| Experiment | Modality Mode | Base Ch / Out Dim | Dropout | LR | Params | Best Epoch | Val Huber Loss | Val `z` R² | Test `z` R² | Test `log` R² | Test Raw MAE (t/ha) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `compact_cnn` | `full` | 16 / 64 | 0.20 | 0.0012 | 96,219 | 4 | 0.48086 | -0.0293 | -0.0898 | 0.8891 | 1.2732 |
| `balanced_spatial_cnn` | `full` | 24 / 96 | 0.25 | 0.0010 | 183,211 | 15 | 0.48075 | -0.0264 | -0.0909 | 0.8907 | **1.2499** |
| **`regularized_spatial_cnn`** *(selected by val loss)* | `full` | 32 / 128 | 0.35 | 0.0007 | 300,155 | 19 | **0.47133** | **-0.0083** | -0.1094 | 0.8861 | 1.2810 |
| `regularized_spatial_cnn_spatial_cnn_only` | `spatial_cnn_only` | 32 / 128 | 0.35 | 0.0007 | 300,155 | 6 | 0.52931 | -0.1565 | -0.1475 | 0.8848 | 1.3147 |
| `regularized_spatial_cnn_context_only` | `context_only` | 32 / 128 | 0.35 | 0.0007 | 300,155 | 20 | **0.45612** | **+0.0297** | **-0.0490** | **0.8886** | 1.2839 |

**Checkpoint saved**: `models/best_multimodal_cnn.pt` (`regularized_spatial_cnn`, `best_epoch = 19`, `300,155` parameters).

---

## 3. Held-Out Test Performance (2020–2022) & Subgroup Diagnostics

From `reports/model_evaluation/evaluation_summary.json` (`n_test = 4,549` across 2020, 2021, 2022):

| Metric Scale | `regularized_spatial_cnn` (`full`) | Training `crop × season` Baseline (`pred_z = 0`) |
|---|---|---|
| Within-Crop Anomaly `z` MAE | **0.8985** | 1.0603 |
| Within-Crop Anomaly `z` RMSE | **1.3619** | 1.4991 |
| Within-Crop Anomaly `z` R² | **-0.1094** *(still substantially beats baseline)* | -0.3441 |
| `log1p(Yield)` MAE | **0.1932** | 0.2236 |
| `log1p(Yield)` RMSE | **0.3068** | 0.3259 |
| `log1p(Yield)` R² | **0.8861** | 0.8714 |
| Physical Yield (`t/ha`) MAE | **1.2810** | 1.4130 |
| Physical Yield (`t/ha`) RMSE | **3.5142** | 3.5940 |
| Physical Yield (`t/ha`) R² | **0.9297** | 0.9265 |

- **Rank & Linear Anomaly Alignment**: Even under strong secular yield drift (`test mean_z = +0.7585`), predicted `pred_z` correlates positively with realized `true_z` (`Pearson r = 0.1244`, `Spearman rho = 0.1620`), and **year-demeaned `Pearson r = 0.1241`** confirms positive cross-district/seasonal anomaly discrimination independent of the annual trend.
- **Per-Crop Breadth (`39` crops with `n_test >= 10`)**: `MultimodalSpatialCNN` improves physical MAE over the training crop × season baseline for **`32 / 39` crops**, and achieves positive held-out within-crop `z` R² for **`8` crops**, led by **Rice** (`n=213`, `z_R2 = +0.2888`, `MAE = 0.3542 vs 0.4988 t/ha`), **Wheat** (`n=74`, `z_R2 = +0.2182`, `MAE = 0.2717 vs 0.4119`), **Jowar** (`n=182`, `z_R2 = +0.1537`, `MAE = 0.3223 vs 0.4851`), **Dry Chillies** (`n=61`, `z_R2 = +0.1426`), **Arhar/Tur** (`n=83`, `z_R2 = +0.1400`), **Moong (Green Gram)** (`n=163`, `z_R2 = +0.0918`), **Safflower** (`n=73`, `z_R2 = +0.0361`), and **Sugarcane** (`n=89`, `z_R2 = +0.0103`, `MAE = 11.385 vs 15.039 t/ha`). High-variance small-sample spice/tuber series (`Garlic` `z_R2 = -56.89`, `Ginger` `-10.35`, `Black Pepper` `-7.01`, `Rapeseed & Mustard` `-5.43`) account for a disproportionate share of pooled `z` squared error.
- **Seasonal Breakdown (`season_wise_test_metrics.csv`)**: **Kharif** (`n=1,793`, the primary rainfed monsoon season) achieves positive held-out **`z_R2 = +0.0358`** (`log_R2 = 0.8826`, `log_MAE = 0.1342`), whereas **Rabi** (`-0.2958`), **Whole Year** (`-0.1689`), and **Summer** (`-0.0970`) show negative `z_R2` largely reflecting secular productivity shifts and irrigation buffering.
- **District & Year Breakdown**: Top district `z_R2` occurs in **Koppal** (`+0.0191`), **Davanagere** (`+0.0184`), and **Belagavi** (`+0.0085`), while `log_R2` remains `0.8294–0.9184` across all 30 districts and all 3 test years (`2020: -0.1468`, `2021: -0.1177`, `2022: -0.0955` in `z_R2`).

---

## 4. Scientific Interpretation & Ablation Findings

1. **Why Negative Pooled `z` R² Coexists with `0.886` `log_R2` and Baseline Gains**:
   - Karnataka agricultural productivity rose substantially between the `2000–2016` training baseline and `2020–2022` (`mean_z = +0.7585`), accompanied by wetter, cooler, greener test years (`eda_statewide_annual_env_trends.csv`: test-period rainfall `1,321–1,477 mm/yr`, mean NDVI `0.549–0.556`, mean VCI `97.2–103.4` exceeding 2000–2016 climatology). Because temporal blocking withholds all `2020–2022` observations without explicit trend extrapolation, a zero-extrapolation `pred_z = 0` baseline suffers `z_R2 = -0.3441`. The CNN reduces this error substantially (`-0.1094`) by responding to wetter/greener environmental anomalies, though unobserved non-climatic technology/irrigation gains remain outside satellite/weather inputs.
2. **Modality Gate Weights & Why `context_only` Outperforms Full Spatial+Context Fusion**:
   - On test samples, the learned softmax fusion gate assigns **`0.8762`** weight to the Context MLP branch (`weather/soil/summary + embeddings`) and **`0.1238`** to the 2D Spatial CNN branch (`reports/figures/cnn_interpretability_ig_and_saliency.png`).
   - Consistently, the **`context_only`** ablation (`val_z_R2 = +0.0297`, `test_z_R2 = -0.0490`) outperforms **`full`** (`val_z_R2 = -0.0083`, `test_z_R2 = -0.1094`) and **`spatial_cnn_only`** (`val_z_R2 = -0.1565`, `test_z_R2 = -0.1475`).
   - **Scientific reason**: Official APY yields are aggregated at the **whole-district** level rather than at pixel/parcel coordinates, and all ~10–15 crops grown in a given `(district, year, season)` share the same underlying 48×48 satellite patch (`2,655` unique patches across `27,590` crop-district rows). Compressed seasonal vegetation/thermal summaries paired with rainfall, VPD, soil wetness, solar radiation, and crop identity therefore offer higher signal-to-noise at district scale than unconstrained 2D convolutional parameters, which slightly overfit the `2000–2016` spatial sample (`2,025` training patches vs `300,155` parameters).
3. **Captum Integrated Gradients Attribution (`reports/model_evaluation/integrated_gradients_importance.csv`)**:
   - Computed over `n = 256` random test samples with `n_steps = 20`:
     - **Top-5 Context Drivers**: `season_vci_mean` (`0.1032`), `season_srad_mean_mj` (`0.0829`), `district_lat` (`0.0691`), `season_dewpoint_mean_c` (`0.0659`), `season_ndvi_cropland_mean` (`0.0610`), followed by `season_sm_top_anomaly` (`0.0569`), `season_temp_max_c` (`0.0524`), and `season_rain_anomaly_pct` (`0.0510`).
     - **Spatial Conv2D Saliency & Channels**: Although scaled down by the `0.1238` spatial gate, `patch_ndvi_anomaly` (`8.09e-5`) and `patch_lst_day_anomaly_c` (`3.71e-5`) lead all 8 patch channels, and the mean spatial saliency map concentrates within the interior district pixels while attenuating padded margins (`cnn_interpretability_ig_and_saliency.png`).

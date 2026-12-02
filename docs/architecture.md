# Deep Learning Architecture Selection & Justification (`MultimodalSpatialCNN`)

## 1. Data Structure & Justification for a 2D Convolutional Neural Network (CNN)
Rather than reshaping tabular district summaries into artificial images or using prohibited temporal/traditional models (LSTM, GRU, Transformers, Random Forest, XGBoost, Linear/Logistic Regression), our architecture is grounded in the **true 2D spatial structure** of Karnataka's MODIS and WorldCover satellite observations:

- Each `(district, agricultural_year, season)` record corresponds to a **genuine 2D geospatial patch `(8, 48, 48)`** centered on the target district's centroid (`~89 km × 89 km` at `~1.85 km` MODIS COG resolution):
  1. `ndvi_mean` (QA-filtered `MOD13Q1`)
  2. `evi_mean` (QA-filtered `MOD13Q1`)
  3. `ndvi_anomaly` (pixel-wise deviation from 2000–2016 training-period seasonal climatology)
  4. `lst_day_c` (QA-filtered `MOD11A2` °C)
  5. `lst_night_c` (QA-filtered `MOD11A2` °C)
  6. `lst_day_anomaly_c` (pixel-wise deviation from 2000–2016 training-period climatology)
  7. `worldcover_cropland_frac` (static 2021 ESA WorldCover cropland fraction)
  8. `district_mask` (binary administrative boundary mask identifying target district pixels vs. neighboring buffer)

- Coarse-resolution rainfall (`CHIRPS 0.25°`) and district meteorology/soil wetness (`NASA POWER`) are **not** upsampled into fake fine-resolution image bands; instead they feed a parallel Context MLP branch alongside learned entity embeddings (`crop_std`, `district_std`, `season_std`).

## 2. PyTorch Architecture (`src/models/multimodal_net.py`)
1. **2D Spatial CNN Encoder (`SpatialPatchCNN`)**:
   - Four sequential `nn.Conv2d(kernel_size=3, padding=1) -> nn.BatchNorm2d -> nn.ReLU` blocks with `nn.MaxPool2d(2)` downsampling (`48→24→12→6`) followed by `nn.AdaptiveAvgPool2d((1, 1))` and `nn.Dropout`.
2. **Environmental & Crop Context Branch (`context_mlp`)**:
   - Concatenates 27 standardized hydro-meteorological, soil-wetness, and seasonal environmental summaries with learned `nn.Embedding` vectors for `crop_std`, `district_std`, and `season_std` through `nn.Linear -> nn.LayerNorm -> nn.ReLU`.
3. **Gated Multimodal Fusion Head**:
   - Computes learned softmax modality weights `[g_spatial_cnn, g_context_mlp]` and predicts standardized within-crop log-yield deviation `pred_z`, reconstructing `pred_log_yield = baseline_log + crop_scale * pred_z` using training-set-only baselines.
4. **Prohibited Architectures**:
   - No LSTM, GRU, CNN-LSTM, Transformer, or traditional ML algorithms are implemented.

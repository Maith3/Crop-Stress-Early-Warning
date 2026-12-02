# Karnataka Multi-Crop Stress and Historical Yield Variability Analysis Using Multimodal Data and Deep Learning

A reproducible, Karnataka-focused multimodal geospatial and deep-learning research study investigating how satellite vegetation/thermal observations (`MOD13Q1`, `MOD11A2`), precipitation (`CHIRPS`), meteorology and soil wetness (`NASA POWER MERRA-2/CERES`), static cropland mapping (`ESA WorldCover 2021`), and historical `DES/APY` crop statistics relate to district-level historical yield variability across **Karnataka, India (`2000–2022`)**.

> **Scope Boundary**: This repository is a **retrospective historical analysis and deep-learning evaluation study** ending at PyTorch CNN training, evaluation, ablation, and Captum interpretation. It does **not** implement future crop-stress early-warning lead-time forecasting, web dashboards, or deployment services. All modeling is built exclusively around **one PyTorch 2D Spatial + Multimodal Context CNN (`MultimodalSpatialCNN`)**; recurrent/transformer architectures and traditional ML baselines are excluded.

---

## 1. Key Study & Data Summary

- **Study Region**: Karnataka, India (`74.0°E–78.7°E`, `11.5°N–18.6°N`), `30` canonical ADM2 districts (`geoBoundaries 2021`, `Bagalkote` to `Yadgir`, with `Ramanagara` standardized to `Bengaluru South`). Post-split `2022-2023` `Vijayanagara` records are excluded from spatial modeling and `2022-2023` `Ballari` records are flagged (`boundary_split_event=True`).
- **Programmatic Crop Discovery**: Discovered dynamically from `39,788` raw Karnataka `DES/APY` records (`61` raw/standardized crop names; `59` valid seasonal crop series after removing `season == 'Total'` duplicates and missing-production placeholders). Without hardcoding crops, transparent eligibility rules selected **`40` qualifying crops** (`27,590` multimodal observations over agricultural years `2000-2001` to `2022-2023`) and automatically excluded `Coconut` due to a `1,391.5×` annual median unit discontinuity in `2020-2021`.
- **Aligned Multimodal Representations**:
  - **Temporal/Tabular Dataset**: `27,590` observations × `12` seasonal time steps × `17` environmental channels (`(27590, 12, 17)`) + seasonal summaries in [`data/processed/integrated_karnataka_multimodal.parquet`](data/processed/integrated_karnataka_multimodal.parquet).
  - **2D Spatial Patch & Context CNN Dataset**: `2,655` unique `(district, agricultural_year, season)` patches of shape `(8, 48, 48)` (`~89 km × 89 km` at `~1.85 km` MODIS COG resolution) paired with `27` standardized weather/soil/vegetation context features and `crop/district/season` embeddings in [`data/processed/dl_dataset.npz`](data/processed/dl_dataset.npz).
  - **Leak-Free Splits**: Train `2000–2016` (`19,067` rows), Validation `2017–2019` (`3,974` rows), Test `2020–2022` (`4,549` rows).

---

## 2. Dataset Provenance & Fallbacks

| Modality | Acquired Source | Spatial / Temporal Coverage | Honest Status & Caveats |
|---|---|---|---|
| **Crop Yield Labels** | Karnataka `DES/APY` mirror (`state_code=29`) | District × Crop × Season (`1997–2022`; `2000–2022` in DL) | Official `UPAg` requires OAuth2; `aps.dac.gov.in` timed out. `Total` season rows, missing-prod zeros, and `Coconut` unit break removed/excluded. |
| **Boundaries** | `geoBoundaries 2021` ADM1/ADM2 (`EPSG:32643` UTM 43N) | `30` Karnataka districts | `Vijayanagara` split (2022) excluded rather than fabricating polygons; `2022-2023` `Ballari` flagged. |
| **Vegetation Indices** | NASA/LP DAAC `MOD13Q1` (`h25v07`, Planetary Computer STAC) | `2000-02` to `2023-05`, 16-day QA-filtered NDVI/EVI | `50.83%` mean pixel valid fraction due to monsoon cloud cover; processed on `1–1.85 km` aligned Karnataka grids. |
| **Land Surface Temp** | NASA/LP DAAC `MOD11A2` (`h25v07`, Terra) | `2000-03` to `2023-05`, 8-day Day/Night LST (°C) | 8-bit `Clear_sky_days` decoded (`74.51%` mean valid fraction); `2×` overview (~1.85 km) used uniformly for 2D grids. |
| **Precipitation** | `UCSB CHIRPS v2.0 Daily` (`p25` fallback) | `2000–2023`, daily Karnataka-clipped (`all_touched=True`) | IRI `0.05°` subsetting endpoint timed out; `0.25°` daily CHC fallback acquired uniformly (`0.0%` missingness). |
| **Weather & Soil Wetness** | `NASA POWER Agroclimatology` (`MERRA-2 / CERES`) | `2000-01-01` to `2023-05-31`, `30` centroids (`256,560` rows) | Open-Meteo `ERA5-Land` hit `HTTP 429` hourly quota; uniform 30-district NASA POWER acquired + FAO-56 `ET0` & Magnus `VPD`. |
| **Cropland Mask** | `ESA WorldCover 2021` v200 (`class == 40`) | Static 2021 fractional cropland on Karnataka grid | `MAPSPAM 2020` Dataverse API returned `HTTP 400` (`guestbookID 380`); WorldCover 2021 is static, not annual crop-type mapping. |

---

## 3. Deep Learning Architecture & Headline Results

`MultimodalSpatialCNN` ([`src/models/multimodal_net.py`](src/models/multimodal_net.py)) pairs a 4-stage PyTorch 2D CNN (`Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d` + `AdaptiveAvgPool2d`) over genuine `(8, 48, 48)` spatial patches with a Context MLP + entity embeddings over 27 environmental/location features, fused via learned softmax modality gates to predict within-crop log-yield deviation `z`.

- **Selected Checkpoint**: `regularized_spatial_cnn` (`300,155` parameters, `best_epoch = 19`) in [`models/best_multimodal_cnn.pt`](models/best_multimodal_cnn.pt).
- **Held-Out Test (`2020–2022`, `n = 4,549`)**:
  - `log1p(Yield)` R² = **`0.8861`** (`MAE = 0.1932`, `RMSE = 0.3068`) vs. training `crop × season` baseline (`R² = 0.8714`, `MAE = 0.2236`).
  - Physical Yield `MAE` = **`1.2810 t/ha`** (`R² = 0.9297`) vs. baseline `1.4130 t/ha` (`R² = 0.9265`), beating baseline MAE on **`32 / 39`** evaluated crops (`Rice z_R2 = +0.2888`, `Wheat +0.2182`, `Jowar +0.1537`; **`Kharif` season overall `z_R2 = +0.0358`**).
  - Pooled within-crop anomaly `z` R² = **`-0.1094`** vs. baseline **`-0.3441`** (negative pooled R² stems from a `+0.7585σ` secular upward yield drift between `2000–2016` and `2020–2022`), while positive anomaly correlation persists (`Pearson r = 0.1244`, `Spearman rho = 0.1620`, year-demeaned `r = 0.1241`).
- **Modality Ablation & Captum Interpretability**:
  - Softmax modality gates average **`0.8762`** (`context_mlp`) vs. **`0.1238`** (`spatial_cnn`), and the `context_only` ablation (`val_z_R2 = +0.0297`, `test_z_R2 = -0.0490`) outperforms `full` (`-0.0083 / -0.1094`) and `spatial_cnn_only` (`-0.1565 / -0.1475`), demonstrating that district-level aggregate APY yield statistics are captured more cleanly by compressed seasonal/weather/crop context than high-dimensional 2D patches shared across all crops in a district-season.
  - Top Captum Integrated Gradients attributions: `season_vci_mean` (`0.1032`), `season_srad_mean_mj` (`0.0829`), `district_lat` (`0.0691`), `season_dewpoint_mean_c` (`0.0659`), `season_ndvi_cropland_mean` (`0.0610`), and `patch_ndvi_anomaly` (`8.09e-5`) among Conv2D image bands.

---

## 4. Repository Layout & Documentation

- **Configuration**: [`config/settings.yaml`](config/settings.yaml), [`config/dataset_config.yaml`](config/dataset_config.yaml), [`config/model_config.yaml`](config/model_config.yaml)
- **Source Modules**: [`src/`](src/) (`data_acquisition/`, `crop_discovery/`, `preprocessing/`, `features/`, `integration/`, `visualization/`, `models/`, `training/`, `evaluation/`, `utils/`)
- **Reproducible CLI Scripts**: [`run_pipeline.py`](run_pipeline.py) and [`scripts/`](scripts/) (`download_data.py`, `discover_crops.py`, `preprocess_data.py`, `extract_features.py`, `integrate_data.py`, `run_eda.py`, `prepare_dl_dataset.py`, `train_model.py`, `evaluate_model.py`, `generate_notebooks.py`, `execute_notebooks.py`)
- **Executed Jupyter Notebooks (`01`–`09`, zero errors)**: [`notebooks/`](notebooks/)
- **Reports & Figures**: [`reports/crop_inventory/`](reports/crop_inventory/), [`reports/tables/`](reports/tables/), [`reports/model_evaluation/`](reports/model_evaluation/), [`reports/figures/`](reports/figures/)
- **Detailed Documentation**:
  - [`docs/dataset_sources.md`](docs/dataset_sources.md) — acquisition URLs, QA rules, fallbacks, and blockers
  - [`docs/crop_inventory.md`](docs/crop_inventory.md) — programmatic crop discovery criteria and full 61-crop table
  - [`docs/data_dictionary.md`](docs/data_dictionary.md) — integrated table, temporal tensor, and CNN dataset schemas
  - [`docs/methodology.md`](docs/methodology.md) — spatio-temporal alignment and leak-free evaluation design
  - [`docs/feature_engineering.md`](docs/feature_engineering.md) — derived vegetation, thermal, rainfall, soil, and 2D patch channels
  - [`docs/architecture.md`](docs/architecture.md) — 2D Spatial CNN architecture justification
  - [`docs/deep_learning.md`](docs/deep_learning.md) — complete training, tuning, ablation, evaluation, and Captum interpretation report
  - [`docs/limitations.md`](docs/limitations.md) — explicit scientific and methodological caveats

---

## 5. Reproduction Commands

```bash
# Run unit tests
python -m pytest -v

# Re-run preprocessing, feature extraction, integration, EDA, CNN dataset prep, training & evaluation using cached Karnataka downloads
python run_pipeline.py --skip-download

# Re-evaluate and regenerate Captum Integrated Gradients & plots from the saved checkpoint
python scripts/evaluate_model.py

# Re-execute all 9 notebooks cleanly via nbconvert (set FORCE_RETRAIN = True in Notebook 08 to re-run CPU training)
python scripts/execute_notebooks.py
```

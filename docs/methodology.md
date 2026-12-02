# Methodology

## 1. Study Design & Scope
This study analyzes **historical district-level crop-condition patterns and agricultural yield variability across Karnataka, India** (`2000-2001` through `2022-2023`, 23 agricultural years). It is strictly a **retrospective multimodal modeling and interpretation study**, not a real-time or future early-warning forecasting system.

## 2. Programmatic Crop Discovery
Rather than pre-selecting Rice, Maize, or Groundnut, `src/crop_discovery/discover.py` inspects all 61 crop names in the Karnataka DES/APY dataset and evaluates each crop using transparent, configurable thresholds in `config/dataset_config.yaml`:
- Exclusion of summary `season == 'Total'` rows to avoid double-counting.
- Exclusion of residual aggregate classes (`^Other `).
- Minimum observations (`>= 150`), years (`>= 10`), and districts (`>= 10`) in the multimodal period (`2000–2022`).
- Valid production-backed yield coverage (`<= 10%` missing, `>= 95%` positive area).
- Automatic annual median yield stability check (`max/min annual median ratio <= 100x`), which objectively flags `Coconut` (`1,391.5x` discontinuity from mixed nut/thousand-nut reporting) without hardcoding crop exclusions.

## 3. Common Spatial and Temporal Representation
- **Spatial Unit**: Karnataka administrative district (`district_std`, 30 pre-Vijayanagara districts matching geoBoundaries 2021 ADM2). Coarse datasets (`CHIRPS`, `ERA5-Land`) are aggregated/sampled at district resolution without claiming sub-grid disaggregation. Satellite observations (`MOD13Q1` 250 m downsampled to ~926 m overview, `MOD11A2` ~926 m native) are aggregated both district-wide and within the static 2021 ESA WorldCover cropland mask (`cropland_frac >= 0.25`).
- **Temporal Unit**: Agricultural years (`Y` to `Y+1`, June `Y` – May `Y+1`) partitioned into **24 semi-monthly intervals** (`0..23`). Each APY record is aligned to its Karnataka growing season calendar:
  - **Kharif**: Jun `Y` – Nov `Y` (steps `0..11`, 12 steps)
  - **Rabi**: Oct `Y` – Mar `Y+1` (steps `8..19`, 12 steps)
  - **Summer**: Jan `Y+1` – May `Y+1` (steps `14..23`, 10 steps resampled to 12 uniform seasonal phase steps)
  - **Whole Year**: Jun `Y` – May `Y+1` (steps `0..23`, 24 steps averaged pairwise into 12 monthly steps)

## 4. Target Representation & Leakage Prevention
- **Target**: Historical yield (`yield_t_ha`, Tonnes/Hectare) transformed as `log1p(yield_t_ha)` and expressed relative to a **training-set-only** `crop × season` baseline (`μ_train(crop, season)`) and scale (`σ_train(crop, season)`):
  $$z = \frac{\log(1 + \text{yield}) - \mu_{\text{train}}(\text{crop}, \text{season})}{\sigma_{\text{train}}(\text{crop}, \text{season})}$$
  This puts diverse crops (e.g., Sugarcane ~88 t/ha vs. Pulses ~0.5 t/ha) on a commensurate stress/variability scale while reconstructing physical `log1p(yield)` and `yield_t_ha`.
- **Leak-Free Temporal Split**:
  - Training: `2000-2001` to `2016-2017` (17 agricultural years)
  - Validation: `2017-2018` to `2019-2020` (3 agricultural years)
  - Test: `2020-2021` to `2022-2023` (3 agricultural years)
- All climatologies (NDVI/EVI/LST/rainfall/soil-moisture anomalies and VCI), imputers, scalers, vocabularies, and crop×season baselines are fitted **strictly on the training split** (`2000–2016`). Target components (`area_ha`, `production_t`) are strictly excluded from model inputs.

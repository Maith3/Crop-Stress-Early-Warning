# Feature Engineering Documentation

All features are derived strictly from MODIS, CHIRPS, ERA5-Land, ESA WorldCover 2021, and district geometry. Neither `area_ha` nor `production_t` is used as a model input.

## 1. Temporal Sequence Tensor (`X_seq`, shape `(N, 12, 17)`)

### Satellite Branch (`X_sat`, 8 channels)
| Channel | Source | Unit | Definition |
|---|---|---|---|
| `ndvi_mean` | MODIS MOD13Q1 | Index [-0.2, 1] | QA-filtered district mean NDVI (`scale = 0.0001`) |
| `evi_mean` | MODIS MOD13Q1 | Index [-0.2, 1] | QA-filtered district mean EVI (`scale = 0.0001`) |
| `ndvi_anomaly` | MODIS MOD13Q1 | Index | Deviation from 2000–2016 training district × semi-month climatology |
| `lst_day_c` | MODIS MOD11A2 | °C | QA-filtered daytime LST (`raw * 0.02 - 273.15`) |
| `lst_night_c` | MODIS MOD11A2 | °C | QA-filtered nighttime LST (`raw * 0.02 - 273.15`) |
| `lst_diurnal_range_c` | MODIS MOD11A2 | °C | `lst_day_c - lst_night_c` |
| `mod13_valid_frac` | MODIS MOD13Q1 | Fraction [0, 1] | Share of district pixels passing MODLAND QA + Pixel Reliability |
| `mod11_valid_frac` | MODIS MOD11A2 | Fraction [0, 1] | Share of district pixels passing MOD11A2 Mandatory QA |

### Hydro-Meteorological & Soil Branch (`X_met`, 9 channels)
| Channel | Source | Unit | Definition |
|---|---|---|---|
| `chirps_rain_mm` | CHIRPS v2.0 | mm | Semi-monthly accumulated district precipitation |
| `chirps_rain_anomaly_mm` | CHIRPS v2.0 | mm | Deviation from 2000–2016 training district × semi-month mean |
| `era5_temp_mean_c` | NASA POWER (MERRA-2) | °C | Semi-monthly mean 2m air temperature (`T2M`) |
| `era5_temp_max_c` | NASA POWER (MERRA-2) | °C | Semi-monthly maximum 2m air temperature (`T2M_MAX`) |
| `era5_vpd_kpa` | Derived (NASA POWER) | kPa | Mean daily vapor pressure deficit via Magnus-Tetens from `T2M`, `T2MDEW` |
| `era5_sm_top_m3m3` | NASA POWER (MERRA-2) | Index [0, 1] | Surface soil wetness (`GWETTOP`, 0–5 cm) |
| `era5_sm_root_m3m3` | NASA POWER (MERRA-2) | Index [0, 1] | Root-zone soil wetness (`GWETROOT`, 0–100 cm) |
| `era5_et0_mm` | Derived (NASA POWER) | mm | Accumulated FAO-56 Penman-Monteith reference evapotranspiration |
| `era5_srad_mj` | NASA POWER (CERES) | MJ/m² | Mean daily downward shortwave solar radiation (`ALLSKY_SFC_SW_DWN`) |

## 2. Static Environmental & Context Features (`X_static`, 18 numeric + 3 embeddings)
- `worldcover_cropland_frac`: Static 2021 ESA WorldCover cropland fraction (`class == 40`).
- `district_lat`, `district_lon`: UTM-projected district centroid coordinates (spatial context).
- Seasonal aggregates across the crop's growing window: `season_rainfall_total_mm`, `season_rain_anomaly_pct`, `season_dry_days_count` (`< 2.5 mm/day` IMD rainy-day cutoff), `season_ndvi_mean`, `season_ndvi_max`, `season_ndvi_cropland_mean`, `season_evi_mean`, `season_vci_mean` (Vegetation Condition Index relative to 2000–2016 min/max), `season_lst_day_mean_c`, `season_lst_day_cropland_c`, `season_vpd_mean_kpa`, `season_sm_top_mean`, `season_sm_root_mean`, `season_water_balance_mm` (`rain - ET0`), `season_heat_stress_days` (`T_max >= 35 °C`).
- Categorical Entity Embeddings: `crop_std`, `district_std`, `season_std`.

## 3. Spatial CNN Patches & Context Vector (`src/models/dataset.py`)
For `MultimodalSpatialCNN`, `prepare_deep_learning_dataset()` builds `data/processed/dl_dataset.npz`:
- **2D Spatial Patch Tensor**: `2,655` unique `(district_std, start_year, season_std)` patches of shape `(8, 48, 48)` cropped around each district's centroid from the `92 × 6 × 426 × 419` (~1.85 km) Karnataka MODIS seasonal raster grid, stacked with static ESA WorldCover 2021 cropland fraction and the district binary boundary mask (`channels = ['ndvi_mean', 'evi_mean', 'ndvi_anomaly', 'lst_day_c', 'lst_night_c', 'lst_day_anomaly_c', 'worldcover_cropland_frac', 'district_mask']`). Channels `0..6` use medians, means, and standard deviations fitted **strictly on training-year patches (`start_year <= 2016`)**; channel `7` (`district_mask`) stays binary `{0, 1}`.
- **27-Feature Context Vector (`x_ctx`)**: `worldcover_cropland_frac`, `district_lat`, `district_lon`, plus 24 seasonal hydro-meteorological, soil-wetness, and district-summary vegetation/thermal variables, imputed and standardized strictly on `split == 'train'` (`19,067` training rows; `3,974` validation rows; `4,549` test rows).

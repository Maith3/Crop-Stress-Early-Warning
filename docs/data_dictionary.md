# Data Dictionary — Integrated Multimodal Dataset

Primary tabular file: `data/processed/integrated_karnataka_multimodal.parquet` (and `.csv`)
Primary temporal tensor: `data/processed/integrated_karnataka_sequences.npy` — shape `(N, 12, 17)`

## Identifiers & Administrative Flags
| Column | Unit / Type | Source | Description |
|---|---|---|---|
| `district_std` | String | geoBoundaries / APY | Standardized Karnataka district name (`Bagalkote` .. `Yadgir`) |
| `district_raw` | String | DES/APY | Original district name in APY source |
| `district_code` | Int | DES/APY | Official LGD / DES district code |
| `crop_std` | String | DES/APY | Standardized crop name from programmatic discovery |
| `crop_raw` | String | DES/APY | Original crop name in APY source |
| `crop_code` | Float | DES/APY | Official DES crop code |
| `crop_type` | String | DES/APY | Crop group (`Cereals`, `Pulses`, `Oilseeds`, `Spices`, `Vegetable`, `Fruits`, `Fiber Crops`, `Sugar`, `Drugs And Narcotics`) |
| `season_std` | String | DES/APY | Standardized cropping season (`Kharif`, `Rabi`, `Summer`, `Whole Year`) |
| `agricultural_year` | String | DES/APY | Indian agricultural year (`YYYY-(YYYY+1)`, Jun–May) |
| `start_year` | Int | DES/APY | Starting calendar year of agricultural year |
| `boundary_split_event` | Bool | Boundaries | `True` for `2022-2023` Ballari records following Vijayanagara bifurcation |

## Target & Reference Yield Columns (Never Used as Model Inputs)
| Column | Unit | Source | Description |
|---|---|---|---|
| `area_ha` | Hectare | DES/APY | Reported cultivated area (excluded from model inputs to prevent denominator leakage) |
| `production_t` | Tonnes | DES/APY | Reported crop production (excluded from model inputs) |
| `yield_t_ha` | Tonnes/Hectare | DES/APY | Official yield (`production_t / area_ha`) |
| `log_yield` | log1p(t/ha) | Derived | Natural log transform `log(1 + yield_t_ha)` |

## Vegetation & Thermal Remote Sensing Features (MODIS)
| Column | Unit | Source | Description |
|---|---|---|---|
| `season_ndvi_mean`, `_max`, `_min`, `_std` | NDVI [-0.2, 1] | MOD13Q1 | QA-filtered seasonal district NDVI statistics |
| `season_ndvi_cropland_mean` | NDVI [-0.2, 1] | MOD13Q1 × WorldCover | NDVI averaged over 2021 cropland pixels (`cropland_frac >= 0.25`) |
| `season_evi_mean`, `season_evi_cropland_mean` | EVI [-0.2, 1] | MOD13Q1 | QA-filtered seasonal EVI (district-wide & cropland-masked) |
| `season_vci_mean` | % [0, 150] | Derived (MOD13Q1) | Vegetation Condition Index relative to 2000–2016 training min/max |
| `season_ndvi_anomaly` | NDVI | Derived (MOD13Q1) | Anomaly vs. 2000–2016 training district × semi-month climatology |
| `season_mod13_valid_frac` | Fraction [0, 1] | MOD13Q1 QA | Fraction of clear/marginal QA pixels |
| `season_lst_day_mean_c`, `_night_mean_c`, `_cropland_c` | °C | MOD11A2 | QA-filtered Day/Night Land Surface Temperature (`raw * 0.02 - 273.15`) |
| `season_lst_anomaly_c` | °C | Derived (MOD11A2) | Day LST anomaly vs. 2000–2016 training baseline |
| `season_clear_sky_days_mean` | Days / 8-day | MOD11A2 | Mean decoded clear-sky days from 8-bit `Clear_sky_days` bitmask |
| `season_mod11_valid_frac` | Fraction [0, 1] | MOD11A2 QA | Fraction of pixels passing Mandatory QA bits 0–1 `<= 1` |

## Precipitation, Weather & Soil Wetness Features (CHIRPS + NASA POWER)
| Column | Unit | Source | Description |
|---|---|---|---|
| `season_rainfall_total_mm` | mm | CHIRPS v2.0 | Total seasonal district rainfall |
| `season_rainfall_anomaly_mm`, `_pct` | mm / % | Derived (CHIRPS) | Deviation from 2000–2016 training seasonal rainfall baseline |
| `season_dry_days_count` | Days | Derived (CHIRPS) | Seasonal days with precipitation `< 2.5 mm` (IMD cutoff) |
| `season_rain_cv` | Ratio | Derived (CHIRPS) | Coefficient of variation across semi-monthly rainfall bins |
| `season_temp_mean_c`, `_max_c`, `_min_c`, `season_dewpoint_mean_c` | °C | NASA POWER (MERRA-2) | Seasonal 2m air and dewpoint temperature summaries |
| `season_vpd_mean_kpa`, `season_vpd_max_kpa` | kPa | Derived (NASA POWER) | Vapor pressure deficit (Magnus-Tetens daily mean & max) |
| `season_sm_top_mean`, `season_sm_root_mean` | Index [0, 1] | NASA POWER (MERRA-2) | Surface (`GWETTOP`, 0–5 cm) & root-zone (`GWETROOT`, 0–100 cm) soil wetness |
| `season_sm_top_anomaly` | Index | Derived (NASA POWER) | Top-soil wetness anomaly vs. 2000–2016 training baseline |
| `season_et0_total_mm` | mm | Derived (NASA POWER) | Accumulated FAO-56 Penman-Monteith reference evapotranspiration |
| `season_water_balance_mm` | mm | CHIRPS − FAO-56 ET0 | Seasonal water balance (`season_rainfall_total_mm - season_et0_total_mm`) |
| `season_srad_mean_mj` | MJ/m² | NASA POWER (CERES) | Mean daily downward shortwave solar radiation |
| `season_heat_stress_days` | Days | Derived (NASA POWER) | Seasonal days with `T2M_MAX >= 35 °C` |

## Static Spatial Context
| Column | Unit | Source | Description |
|---|---|---|---|
| `worldcover_cropland_frac` | Fraction [0, 1] | ESA WorldCover 2021 | Static 2021 district cropland fraction (`class == 40`) |
| `district_lat`, `district_lon` | Degrees | geoBoundaries | UTM-projected district centroid coordinates |

## Spatial CNN Deep Learning Dataset (`data/processed/dl_dataset.npz`)
Prepared by `src/models/dataset.py` (`prepare_deep_learning_dataset()`) with metadata in `data/processed/dl_metadata.parquet` and training-fitted scalers/vocabularies in `data/processed/dl_preprocessing_artifacts.json`:
- `patches`: `(2655, 8, 48, 48)` (`float32`), one unique 48×48 patch (~89 km × 89 km at ~1.85 km resolution) per `(district_std, start_year, season_std)` across 8 channels (`ndvi_mean`, `evi_mean`, `ndvi_anomaly`, `lst_day_c`, `lst_night_c`, `lst_day_anomaly_c`, `worldcover_cropland_frac`, `district_mask`).
- `x_ctx`: `(27590, 27)` (`float32`), standardized numeric context features fitted strictly on `split == 'train'` (`19,067` train / `3,974` val / `4,549` test).
- `crop_idx`, `district_idx`, `season_idx`: integer entity indices mapped from training-set vocabularies (`40` crops + `<UNK>`, `30` districts + `<UNK>`, `4` seasons + `<UNK>`).
- `baseline_log`, `crop_scale`, `y_log`, `y_raw`, `y_z`: training `crop × season` baseline log-yield, scale, targets, and temporal split indicator.

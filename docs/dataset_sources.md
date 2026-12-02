# Dataset Sources & Provenance (Karnataka, India)

All datasets are restricted to **Karnataka, India** (`74.0°E–78.7°E`, `11.5°N–18.6°N`).

## 1. Historical Agricultural Statistics — Karnataka DES/APY
- **Primary Data Acquired**: `data/raw/apy/karnataka_apy_raw.csv` (39,788 Karnataka rows, `1997-1998` to `2022-2023`, 31 district names, 61 raw crop names)
- **Provenance**: Mirror of Directorate of Economics & Statistics (DES) / Ministry of Agriculture & Farmers Welfare District-Wise Area, Production, and Yield (APY) records, preserving official `state_code=29`, `district_code`, `crop_code`, `crop_type`, `season`, and explicit units (`Hectare`, `Tonnes`, `Tonnes/Hectare`).
- **Official Portal Check**:
  - `https://aps.dac.gov.in/APY/Public_Report1.aspx`: Connection timed out (`ConnectTimeout`) during automated retrieval.
  - `https://data.upag.gov.in/api/v1/openapi.json`: Requires `OAuth2PasswordBearer` credentials (`POST /v1/upag/api-data-share/login`).
- **Key Quality Findings**:
  - `season == 'Total'` (6,610 rows) duplicates `Kharif` + `Rabi` + `Summer` records and is excluded before analysis.
  - 171 rows have `production == NaN` with `yield == 0.0` coerced placeholder values; these are filtered out.
  - `Coconut` exhibits a 1,391.5× annual median discontinuity in `2020-2021` (reported in thousand nuts/ha vs. nuts/ha elsewhere, mislabeled `Tonnes/Hectare`) and is automatically excluded from multi-crop DL training while retained in the descriptive inventory.

## 2. Administrative Boundaries — geoBoundaries IND ADM1 / ADM2
- **Source**: geoBoundaries (`gbOpen`, `2021` boundary representation), clipped strictly to Karnataka ADM1 (`>50%` intersection area in UTM 43N / `EPSG:32643`).
- **Coverage**: 30 districts (`Bagalkote` through `Yadgir`, with `Ramanagara` standardized to `Bengaluru South`).
- **Boundary Split Handling**:
  - `Vijayanagara` was carved out of `Ballari` and appears in APY only in `2022-2023` (75 rows). Because the 2021 ADM2 boundary represents undivided `Ballari`, `Vijayanagara` is excluded from spatial modeling and `2022-2023` `Ballari` rows are explicitly flagged with `boundary_split_event=True`.
  - Earlier splits (`Bagalkote`, `Chamarajanagar`, `Davanagere`, `Gadag`, `Haveri`, `Koppal`, `Udupi` in `1998`; `Bengaluru South`, `Chikkaballapura` in `2007`; `Yadgir` in `2010`) are already separated in 2021 ADM2; historical pre-split parent district records remain intact without artificial redistribution.

## 3. Satellite Vegetation — MODIS `MOD13Q1` Collection 6.1
- **Source**: NASA/LP DAAC `MOD13Q1` (`modis-13Q1-061` on Microsoft Planetary Computer STAC, Sinusoidal tile `h25v07`, `2000-02` to `2023-05`).
- **Native Resolution / Temporal Cadence**: 250 m native, 16-day composite; processed on the aligned `840 × 822` (~926.6 m) `h25v07` Karnataka window (`4×` COG overview).
- **Bands & Processing**: `250m_16_days_NDVI`, `250m_16_days_EVI`, `250m_16_days_VI_Quality`, `250m_16_days_pixel_reliability`. Scale factor `0.0001`, valid range `[-2000, 10000]`, fill `-3000`. Quality filtering retains pixels with MODLAND QA bits 0–1 `<= 1` and `pixel_reliability in {0, 1}`.

## 4. Land Surface Temperature — MODIS `MOD11A2` Collection 6.1
- **Source**: NASA/LP DAAC `MOD11A2` (`modis-11A2-061` filtered strictly to Terra `MOD11A2`, tile `h25v07`, `2000-03` to `2023-05`).
- **Native Resolution / Cadence**: ~926.6 m (~1 km), 8-day composite.
- **Bands & Processing**: `LST_Day_1km`, `LST_Night_1km`, `QC_Day`, `QC_Night`, `Clear_sky_days`. Valid range `[7500, 65535]`, converted to °C via `raw * 0.02 - 273.15`. Quality filtering checks Mandatory QA bits 0–1 `<= 1`. `Clear_sky_days` is decoded as an 8-bit bitmask (`popcount(val & 0xFF)`).

## 5. Precipitation — UCSB CHIRPS v2.0 Daily
- **Source**: Climate Hazards Group InfraRed Precipitation with Station data (`CHIRPS v2.0` Daily, `data.chc.ucsb.edu`), sliced strictly to Karnataka (`74.0°E–78.7°E`, `11.5°N–18.6°N`) immediately upon download (`0.25°` daily fallback when `0.05°` IRI Data Library server-side endpoint timed out).
- **Units & Aggregation**: `mm/day` (`>= 0`, fill `< 0` masked as `NaN`), area-averaged over rasterized district polygons (`all_touched=True`).

## 6. Weather & Soil Wetness — NASA POWER Agroclimatology (Fallback for ERA5-Land Quota)
- **Primary Candidate Evaluated**: `ECMWF ERA5-Land` via Open-Meteo Historical Weather API (`models=era5_land`). Successfully retrieved initial district batches before hitting Open-Meteo's server-enforced hourly quota (`HTTP 429 Retry-After: 2066s`). Copernicus CDS (`cdsapi`) requires interactive registration/API tokens.
- **Uniformly Acquired Source**: **NASA POWER Agroclimatology Daily (`MERRA-2 / CERES`)** via `https://power.larc.nasa.gov/api/temporal/daily/point` (`community=AG`, `2000-01-01` to `2023-05-31`, 8,552 days × 30 Karnataka district centroids = 256,560 uniform rows).
- **Variables & Units**: `T2M` (°C mean), `T2M_MAX` (°C max), `T2M_MIN` (°C min), `T2MDEW` (°C dewpoint), `WS2M` (m/s 2m wind speed), `RH2M` (%), `ALLSKY_SFC_SW_DWN` (MJ/m²/day downward shortwave radiation), `GWETTOP` (0–5 cm dimensionless surface soil wetness `[0, 1]`), `GWETROOT` (0–100 cm dimensionless root-zone soil wetness `[0, 1]`), plus derived FAO-56 Penman-Monteith `ET0` (mm/day) and Magnus-Tetens `VPD` (kPa).

## 7. Static Cropland Mask — ESA WorldCover 2021
- **Source**: ESA WorldCover 10 m 2021 v200 (`esa-worldcover` on Planetary Computer STAC), class `40` (cropland), aggregated to pixel fraction on the 1 km `h25v07` Karnataka grid. Used strictly as a static 2021 general cropland spatial weight (not annual crop-type ground truth).

## 8. Blocked / Manual-Access Dataset — MAPSPAM 2020
- **Source**: IFPRI Spatial Production Allocation Model 2020 (`doi:10.7910/DVN/SWPENT`).
- **Access Status**: Programmatic Dataverse API file access returns `HTTP 400` requiring interactive web Guestbook completion (`guestbookID 380`). Exact manual download instructions are preserved in `data/raw/mapspam_2020/mapspam_status.json` and `src/data_acquisition/mapspam_handler.py` supports automatic Karnataka clipping if downloaded manually.

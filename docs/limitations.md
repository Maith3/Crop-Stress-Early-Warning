# Scientific Limitations & Methodological Caveats

1. **District-Level Spatial Granularity (No Field-Level Inference)**:
   - Agricultural yield labels (`DES/APY`) exist only at district level (`district × crop × season × year`). District-averaged MODIS NDVI/EVI/LST and CHIRPS/ERA5-Land indicators reflect district environmental conditions rather than direct field-level measurements of individual crop parcels.
2. **Static 2021 Cropland Mask vs. Annual Crop-Specific Maps**:
   - `MAPSPAM 2020` (`doi:10.7910/DVN/SWPENT`) requires interactive Dataverse Guestbook submission (`HTTP 400 guestbookID 380`), and `ESA WorldCereal 2021` Zenodo API returned `HTTP 403`. Consequently, static **ESA WorldCover 2021** (`class == 40`) is used as a general cropland mask (not crop-type-specific and not time-varying across 2000–2022).
3. **District Boundary Splits (Ballari & Vijayanagara)**:
   - `geoBoundaries 2021` ADM2 represents Karnataka's 30 districts prior to the Vijayanagara split. `Vijayanagara` appears in APY only in `2022-2023` (75 rows) and is excluded from spatial modeling rather than fabricating split boundaries; `2022-2023` `Ballari` records are explicitly flagged (`boundary_split_event=True`). Earlier splits (`Ramanagara/Bengaluru South`, `Chikkaballapura` 2007; `Yadgir` 2010) are preserved as distinct post-split polygons without redistributing parent-district history.
4. **APY Mirror Anomalies & Unit Consistency**:
   - The `Coconut` series shows a 1,391.5× median jump in `2020-2021` due to mixed nut/thousand-nut reporting under a nominal `Tonnes/Hectare` label; automated discovery flags and excludes `Coconut` from multi-crop training. Rows where `production` was `NaN` (with `yield` coerced to `0.0`) are removed.
5. **Meteorological & Soil Reanalysis Fallback & Resolution**:
   - `CHIRPS` uses `0.25°` daily fallback when `0.05°` IRI server-side subsetting times out (`p25` clipped to Karnataka and aggregated via `all_touched=True`).
   - Open-Meteo `ERA5-Land` hit its free-tier hourly API quota (`HTTP 429 Retry-After: 2066s`) during multi-district extraction; to avoid non-uniform data or missing districts within execution constraints, uniform 30-district daily meteorological and soil-wetness sequences (`2000–2023`) were acquired from **NASA POWER Agroclimatology (`MERRA-2 / CERES`, 0.5°)** at UTM district centroids, computing FAO-56 Penman-Monteith `ET0` and Magnus-Tetens `VPD`. Resampling or centroid extraction does not create sub-grid spatial information.
6. **Observational Association vs. Causation**:
   - Integrated Gradients, spatial saliency maps, and modality gates quantify predictive sensitivity in historical data and do not prove causal agronomic relationships; unobserved management factors (irrigation expansion, cultivar adoption, fertilizer use, MSP policy) contribute to yield trends.

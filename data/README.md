# Data Directory Layout (`Karnataka, India`)

All datasets stored in this repository are strictly filtered/clipped to **Karnataka, India** (`74.0°E–78.7°E`, `11.5°N–18.6°N`).

## Subdirectories

- `data/raw/apy/` — Karnataka-only historical agricultural statistics (`karnataka_apy_raw.csv`, 39,788 rows, 1997–98 to 2022–23) and SHA-256 provenance metadata (`apy_provenance.json`).
- `data/raw/boundaries/` — Karnataka ADM2 district GeoJSON (`karnataka_districts.geojson`, 30 districts from geoBoundaries 2021) and UTM-projected centroids (`karnataka_district_centroids.csv`).
- `data/raw/chirps/` — Karnataka-clipped daily CHIRPS v2.0 NetCDFs (`chirps_karnataka_<year>.nc`).
- `data/raw/era5_land/` — Per-district ERA5-Land daily weather & soil moisture caches (`era5_land_<district>.parquet`).
- `data/raw/modis_mod13q1/` — Per-year MODIS MOD13Q1 Collection 6.1 Karnataka district NDVI/EVI summaries (`mod13q1_<year>.parquet`).
- `data/raw/modis_mod11a2/` — Per-year MODIS MOD11A2 Collection 6.1 Karnataka district Day/Night LST summaries (`mod11a2_<year>.parquet`).
- `data/raw/worldcover/` — ESA WorldCover 2021 10 m cropland mask resampled onto the Karnataka 1 km MODIS Sinusoidal grid (`karnataka_cropland_1km.npy`).
- `data/raw/mapspam_2020/` — Status file documenting the Harvard Dataverse interactive Guestbook requirement (`guestbookID=380`); place manual downloads here if acquired.
- `data/interim/` — Cleaned APY tables, aligned environmental daily & semi-monthly panels, and seasonal feature caches.
- `data/processed/` — Final integrated multimodal tables (`integrated_karnataka_multimodal.parquet` / `.csv`), temporal sequence tensors (`integrated_karnataka_sequences.npy`), and leak-free PyTorch splits (`dl_dataset.npz`, `dl_metadata.parquet`, `dl_preprocessing_artifacts.json`).

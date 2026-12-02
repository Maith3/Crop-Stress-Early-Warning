"""Karnataka district boundary acquisition and standardization module."""
from __future__ import annotations

import io
from pathlib import Path

import geopandas as gpd
import requests

from src.utils.config import load_all_configs, resolve_path
from src.utils.constants import DISTRICT_ALIAS_MAP
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def standardize_district_name(raw_name: str) -> str:
    key = str(raw_name).strip().lower()
    return DISTRICT_ALIAS_MAP.get(key, str(raw_name).strip())


def download_karnataka_boundaries(force: bool = False) -> Path:
    """Download India ADM1/ADM2 from geoBoundaries and extract Karnataka districts only."""
    cfg = load_all_configs()
    b_cfg = cfg["dataset"]["datasets"]["boundaries"]

    out_geojson = resolve_path(b_cfg["raw_geojson"])
    centroids_csv = resolve_path(b_cfg["centroids_csv"])
    out_geojson.parent.mkdir(parents=True, exist_ok=True)

    if out_geojson.exists() and centroids_csv.exists() and not force:
        logger.info("Karnataka boundaries already exist at %s; skipping download.", out_geojson)
        return out_geojson

    headers = {"User-Agent": "Karnataka-Crop-Stress-Research/1.0"}
    logger.info("Fetching geoBoundaries ADM1 metadata...")
    adm1_meta = requests.get(b_cfg["adm1_api"], headers=headers, timeout=30).json()
    adm2_meta = requests.get(b_cfg["adm2_api"], headers=headers, timeout=30).json()

    logger.info("Downloading India ADM1 GeoJSON...")
    r1 = requests.get(adm1_meta["gjDownloadURL"], headers=headers, timeout=120)
    r1.raise_for_status()
    gdf_adm1 = gpd.read_file(io.BytesIO(r1.content))

    ka_state = gdf_adm1[gdf_adm1["shapeName"].astype(str).str.lower().str.contains("karnataka", na=False)]
    if ka_state.empty:
        raise ValueError("Could not locate Karnataka polygon in geoBoundaries ADM1.")
    ka_geom = ka_state.geometry.union_all()

    logger.info("Downloading India ADM2 GeoJSON and clipping to Karnataka...")
    r2 = requests.get(adm2_meta["gjDownloadURL"], headers=headers, timeout=120)
    r2.raise_for_status()
    gdf_adm2 = gpd.read_file(io.BytesIO(r2.content))

    # Project to UTM 43N (EPSG:32643) for accurate area overlap & centroids
    gdf_adm2_utm = gdf_adm2.to_crs(epsg=32643)
    ka_geom_utm = gpd.GeoSeries([ka_geom], crs=gdf_adm1.crs).to_crs(epsg=32643).iloc[0]

    inter_area = gdf_adm2_utm.geometry.intersection(ka_geom_utm).area
    overlap_frac = inter_area / gdf_adm2_utm.geometry.area.clip(lower=1.0)
    ka_districts = gdf_adm2[overlap_frac > 0.50].copy()

    ka_districts["district_raw_boundary"] = ka_districts["shapeName"].astype(str)
    ka_districts["district_std"] = ka_districts["district_raw_boundary"].map(standardize_district_name)
    ka_districts = ka_districts.sort_values("district_std").reset_index(drop=True)
    ka_districts["district_idx"] = range(1, len(ka_districts) + 1)

    centroids_utm = ka_districts.to_crs(epsg=32643).geometry.centroid
    centroids_ll = gpd.GeoSeries(centroids_utm, crs="EPSG:32643").to_crs(epsg=4326)
    ka_districts["centroid_lon"] = centroids_ll.x
    ka_districts["centroid_lat"] = centroids_ll.y
    ka_districts["area_km2"] = ka_districts.to_crs(epsg=32643).geometry.area / 1e6

    ka_districts.to_file(out_geojson, driver="GeoJSON")
    ka_districts[
        ["district_idx", "district_std", "district_raw_boundary", "shapeID", "centroid_lat", "centroid_lon", "area_km2"]
    ].to_csv(centroids_csv, index=False)

    logger.info(
        "Saved %d Karnataka district boundaries to %s (note: geoBoundaries 2021 represents pre-Vijayanagara 30 districts).",
        len(ka_districts),
        out_geojson,
    )
    return out_geojson


if __name__ == "__main__":
    download_karnataka_boundaries()

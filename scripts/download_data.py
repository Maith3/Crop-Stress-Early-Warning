"""CLI entry point to acquire all Karnataka datasets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_acquisition.apy_downloader import download_karnataka_apy
from src.data_acquisition.boundaries_downloader import download_karnataka_boundaries
from src.data_acquisition.chirps_downloader import acquire_and_aggregate_chirps
from src.data_acquisition.era5_land_downloader import acquire_era5_land
from src.data_acquisition.mapspam_handler import check_and_extract_mapspam
from src.data_acquisition.modis_downloader import acquire_modis_and_worldcover
from src.utils.logging_utils import get_logger

logger = get_logger("scripts.download_data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire Karnataka-only multimodal datasets.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument("--skip-modis", action="store_true", help="Skip MODIS acquisition.")
    parser.add_argument("--skip-chirps", action="store_true", help="Skip CHIRPS acquisition.")
    parser.add_argument("--skip-era5", action="store_true", help="Skip ERA5-Land acquisition.")
    args = parser.parse_args()

    download_karnataka_apy(force=args.force)
    download_karnataka_boundaries(force=args.force)
    check_and_extract_mapspam()

    if not args.skip_chirps:
        acquire_and_aggregate_chirps(force=args.force)
    if not args.skip_era5:
        acquire_era5_land(force=args.force)
    if not args.skip_modis:
        acquire_modis_and_worldcover(force=args.force)

    logger.info("Data acquisition pipeline completed.")


if __name__ == "__main__":
    main()

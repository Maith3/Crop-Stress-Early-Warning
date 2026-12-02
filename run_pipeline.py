"""End-to-end reproducible runner for the Karnataka Multimodal Spatial CNN pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.crop_discovery.discover import run_crop_discovery
from src.data_acquisition.apy_downloader import download_karnataka_apy
from src.data_acquisition.boundaries_downloader import download_karnataka_boundaries
from src.data_acquisition.chirps_downloader import acquire_and_aggregate_chirps
from src.data_acquisition.era5_land_downloader import acquire_era5_land
from src.data_acquisition.mapspam_handler import check_and_extract_mapspam
from src.data_acquisition.modis_downloader import acquire_modis_and_worldcover
from src.data_acquisition.modis_spatial_grids import extract_karnataka_spatial_seasonal_grids
from src.evaluation.evaluate import run_evaluation_and_interpretation
from src.features.seasonal_features import extract_seasonal_features_and_sequences
from src.integration.integrate_multimodal import integrate_multimodal_dataset
from src.models.dataset import prepare_deep_learning_dataset
from src.preprocessing.apy_preprocessor import preprocess_apy_data
from src.preprocessing.environmental_preprocessor import preprocess_environmental_streams
from src.training.trainer import run_training_and_ablation
from src.utils.logging_utils import get_logger
from src.visualization.plots import run_eda_pipeline

logger = get_logger("run_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Karnataka multimodal CNN pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Use cached raw/interim downloads.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw/interim data.")
    args = parser.parse_args()

    if not args.skip_download:
        logger.info("Stage 1: Data Acquisition (Karnataka-only)")
        download_karnataka_apy(force=args.force_download)
        download_karnataka_boundaries(force=args.force_download)
        check_and_extract_mapspam()
        acquire_and_aggregate_chirps(force=args.force_download)
        acquire_era5_land(force=args.force_download)
        acquire_modis_and_worldcover(force=args.force_download)
        extract_karnataka_spatial_seasonal_grids(force=args.force_download)

    logger.info("Stage 2: Programmatic Crop Discovery")
    run_crop_discovery()

    logger.info("Stage 3: Preprocessing & Cleaning")
    preprocess_apy_data()
    preprocess_environmental_streams()

    logger.info("Stage 4: Feature Extraction")
    extract_seasonal_features_and_sequences()

    logger.info("Stage 5: Multimodal Data Integration")
    integrate_multimodal_dataset()

    logger.info("Stage 6: Exploratory Data Analysis")
    run_eda_pipeline()

    logger.info("Stage 7: Spatial CNN Dataset Preparation (Leak-Free)")
    prepare_deep_learning_dataset()

    logger.info("Stage 8: PyTorch MultimodalSpatialCNN Training & Modality Ablation")
    run_training_and_ablation()

    logger.info("Stage 9: Model Evaluation & Captum Interpretation")
    run_evaluation_and_interpretation()

    logger.info("All pipeline stages completed successfully.")


if __name__ == "__main__":
    main()

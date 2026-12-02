"""CLI entry point for preprocessing agricultural and environmental datasets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.apy_preprocessor import preprocess_apy_data
from src.preprocessing.environmental_preprocessor import preprocess_environmental_streams
from src.utils.logging_utils import get_logger

logger = get_logger("scripts.preprocess_data")

if __name__ == "__main__":
    preprocess_apy_data()
    preprocess_environmental_streams()
    logger.info("Preprocessing pipeline completed.")

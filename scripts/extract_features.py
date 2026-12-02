"""CLI entry point for seasonal feature extraction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.seasonal_features import extract_seasonal_features_and_sequences

if __name__ == "__main__":
    extract_seasonal_features_and_sequences()

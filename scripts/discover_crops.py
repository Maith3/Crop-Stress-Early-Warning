"""CLI entry point for programmatic Karnataka crop discovery."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crop_discovery.discover import run_crop_discovery

if __name__ == "__main__":
    inv_df, summary = run_crop_discovery()
    print(f"Qualified crops ({summary['qualified_for_dl_modeling_count']}): {summary['qualified_crops']}")

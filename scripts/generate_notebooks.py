"""Generate the 9 modular project Jupyter notebooks referencing src/ modules directly."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_nb(cells: List[Tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = []
    for kind, src in cells:
        if kind == "md":
            nb["cells"].append(nbf.v4.new_markdown_cell(src.strip()))
        else:
            nb["cells"].append(nbf.v4.new_code_cell(src.strip()))
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    return nb


SETUP_CODE = """
import sys
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("Project root:", ROOT)
"""

NOTEBOOKS = {
    "notebooks/01_dataset_exploration/01_karnataka_dataset_exploration.ipynb": [
        ("md", "# 01. Karnataka Multimodal Dataset Exploration\nInspects the raw Karnataka DES/APY statistics, ADM2 district boundaries, MODIS, CHIRPS, ERA5-Land, and WorldCover provenance."),
        ("code", SETUP_CODE),
        ("code", """
import json
import pandas as pd
import geopandas as gpd
from src.utils.config import load_all_configs, resolve_path

cfg = load_all_configs()
apy_raw = pd.read_csv(resolve_path(cfg["dataset"]["datasets"]["apy"]["raw_file"]))
prov = json.loads(resolve_path(cfg["dataset"]["datasets"]["apy"]["metadata_file"]).read_text())
gdf = gpd.read_file(resolve_path(cfg["dataset"]["datasets"]["boundaries"]["raw_geojson"]))

print("APY Karnataka rows:", len(apy_raw), "| columns:", list(apy_raw.columns))
print("Years:", prov["years_covered"][0], "to", prov["years_covered"][-1])
print("Seasons:", apy_raw["season"].value_counts().to_dict())
print("Boundary districts:", len(gdf))
apy_raw.head()
"""),
        ("code", """
from src.data_acquisition.mapspam_handler import check_and_extract_mapspam
ms_status = check_and_extract_mapspam()
print("MAPSPAM 2020 status:", json.dumps(ms_status, indent=2))
"""),
    ],
    "notebooks/02_crop_discovery/02_programmatic_crop_discovery.ipynb": [
        ("md", "# 02. Programmatic Karnataka Crop Discovery\nDiscovers all crops dynamically from Karnataka DES/APY data without hardcoded crop lists and records transparent inclusion/exclusion decisions."),
        ("code", SETUP_CODE),
        ("code", """
from src.crop_discovery.discover import run_crop_discovery

inv_df, summary = run_crop_discovery()
print(f"Total standardized crops: {summary['total_standardized_crops']}")
print(f"Qualified for DL modeling ({summary['qualified_for_dl_modeling_count']}): {summary['qualified_crops']}")
inv_df[["standardized_crop_name", "crop_type", "multimodal_rows_2000_2022", "years_covered_multimodal", "districts_multimodal", "qualifies_for_dl_modeling", "exclusion_reason"]].head(30)
"""),
        ("code", """
inv_df[~inv_df["qualifies_for_dl_modeling"]][["standardized_crop_name", "multimodal_rows_2000_2022", "years_covered_multimodal", "exclusion_reason"]]
"""),
    ],
    "notebooks/03_preprocessing/03_data_preprocessing.ipynb": [
        ("md", "# 03. Preprocessing & Modality Quality Control\nPreprocesses Karnataka APY records (removing `Total` duplicate summaries, flagging Ballari/Vijayanagara boundary changes) and aligns CHIRPS, ERA5-Land, MODIS MOD13Q1, and MOD11A2 onto a leak-free semi-monthly panel."),
        ("code", SETUP_CODE),
        ("code", """
import json
import pandas as pd
from src.preprocessing.apy_preprocessor import preprocess_apy_data
from src.preprocessing.environmental_preprocessor import preprocess_environmental_streams
from src.utils.config import resolve_path

out_all, out_dl = preprocess_apy_data()
env_panel = preprocess_environmental_streams()

apy_audit = json.loads(resolve_path("data/interim/apy_preprocessing_audit.json").read_text())
env_audit = json.loads(resolve_path("data/interim/environmental_preprocessing_audit.json").read_text())
print("APY audit:", json.dumps(apy_audit, indent=2))
print("Environmental audit:", json.dumps(env_audit, indent=2))
"""),
    ],
    "notebooks/04_feature_extraction/04_multimodal_feature_extraction.ipynb": [
        ("md", "# 04. Multimodal Seasonal Feature Extraction & Sequence Tensors\nConstructs intra-seasonal temporal sequences `(N, 12, 17)` aligned to Kharif, Rabi, Summer, and Whole Year calendars alongside seasonal environmental summaries."),
        ("code", SETUP_CODE),
        ("code", """
import numpy as np
from src.features.seasonal_features import extract_seasonal_features_and_sequences, TEMPORAL_CHANNELS

summary_df, seq_dict = extract_seasonal_features_and_sequences()
print("Seasonal feature summaries:", summary_df.shape)
print("Temporal channels (17):", TEMPORAL_CHANNELS)
sample_key = next(iter(seq_dict))
print("Sample key:", sample_key, "| sequence shape:", seq_dict[sample_key].shape)
summary_df.head()
"""),
    ],
    "notebooks/05_data_integration/05_multimodal_data_integration.ipynb": [
        ("md", "# 05. Multimodal Data Integration\nJoins cleaned APY yield records with seasonal features and synchronized satellite/weather sequences at `district x crop x season x agricultural_year` granularity."),
        ("code", SETUP_CODE),
        ("code", """
import json
import numpy as np
import pandas as pd
from src.integration.integrate_multimodal import integrate_multimodal_dataset
from src.utils.config import resolve_path

out_pq, out_seq = integrate_multimodal_dataset()
df_int = pd.read_parquet(out_pq)
seqs = np.load(out_seq)
meta = json.loads(resolve_path("data/processed/integration_summary.json").read_text())
print("Integrated rows:", len(df_int), "| sequence tensor:", seqs.shape)
print("Summary:", json.dumps(meta, indent=2))
"""),
    ],
    "notebooks/06_exploratory_data_analysis/06_karnataka_eda.ipynb": [
        ("md", "# 06. Exploratory Data Analysis (Spatial, Temporal, Crop-Wise & Statistical)\nAnalyses all discovered Karnataka crops, spatial environmental gradients, temporal anomalies, and correlations with yield variability."),
        ("code", SETUP_CODE),
        ("code", """
import json
import pandas as pd
from IPython.display import Image, display
from src.visualization.plots import run_eda_pipeline
from src.utils.config import resolve_path

fig_dir = run_eda_pipeline()
eda_summary = json.loads(resolve_path("reports/tables/eda_summary.json").read_text())
print(json.dumps(eda_summary, indent=2))
"""),
        ("code", """
for fname in [
    "eda_karnataka_spatial_maps.png",
    "eda_crop_observation_counts.png",
    "eda_temporal_environmental_trends.png",
    "eda_correlation_heatmap.png",
    "eda_seasonal_environmental_boxplots.png",
]:
    display(Image(filename=str(fig_dir / fname)))
"""),
    ],
    "notebooks/07_deep_learning_dataset_preparation/07_dl_dataset_preparation.ipynb": [
        ("md", "# 07. Deep Learning Spatial Patch & Context Dataset Preparation\nPrepares genuine 48x48 8-channel geospatial MODIS+WorldCover+District patches `(P, 8, 48, 48)` plus standardized weather/soil/crop context vectors with leak-free temporal splits."),
        ("code", SETUP_CODE),
        ("code", """
import json
import numpy as np
from src.models.dataset import prepare_deep_learning_dataset
from src.utils.config import resolve_path

out_npz, out_meta = prepare_deep_learning_dataset()
artifacts = json.loads(resolve_path("data/processed/dl_preprocessing_artifacts.json").read_text())
data = np.load(out_npz)
print("Split counts:", artifacts["split_counts"])
print("unique spatial patches:", data["patches"].shape, "| x_ctx:", data["x_ctx"].shape)
"""),
    ],
    "notebooks/08_deep_learning_model_development/08_dl_training_and_ablation.ipynb": [
        ("md", "# 08. PyTorch MultimodalSpatialCNN Training, Tuning & Ablation\nTrains `MultimodalSpatialCNN` (`Conv2d` spatial patch branch + context MLP) with hyperparameter tuning and modality ablations (`full`, `spatial_cnn_only`, `context_only`). Set `FORCE_RETRAIN = True` to re-run full CPU/GPU training from scratch."),
        ("code", SETUP_CODE),
        ("code", """
import json
import pandas as pd
import torch
from src.training.trainer import run_training_and_ablation
from src.utils.config import resolve_path

FORCE_RETRAIN = False
ckpt_path = resolve_path("models/best_multimodal_cnn.pt")
exp_csv = resolve_path("reports/model_evaluation/cnn_experiments_summary.csv")
hist_csv = resolve_path("reports/model_evaluation/training_history.csv")

if FORCE_RETRAIN or not (ckpt_path.exists() and exp_csv.exists()):
    ckpt_path = run_training_and_ablation()

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
exp_df = pd.read_csv(exp_csv)
hist_df = pd.read_csv(hist_csv)
print("Loaded checkpoint:", ckpt_path, "| best_epoch:", ckpt["best_epoch"], "| n_parameters:", ckpt["n_parameters"])
print("Best model params:", json.dumps(ckpt["model_params"], indent=2))
print("\\nTraining history tail:")
print(hist_df.tail(5).to_string(index=False))
exp_df
"""),
    ],
    "notebooks/09_model_evaluation/09_evaluation_and_interpretation.ipynb": [
        ("md", "# 09. CNN Evaluation & Captum Integrated Gradients Interpretation\nEvaluates test-set generalization across crops, districts, seasons, and years, and interprets spatial saliency and Integrated Gradients attributions."),
        ("code", SETUP_CODE),
        ("code", """
import json
import pandas as pd
from IPython.display import Image, display
from src.evaluation.evaluate import run_evaluation_and_interpretation
from src.utils.config import resolve_path

summary_path = run_evaluation_and_interpretation()
summary = json.loads(summary_path.read_text())
print(json.dumps(summary, indent=2))

crop_df = pd.read_csv(resolve_path("reports/model_evaluation/crop_wise_test_metrics.csv"))
print("\\nTop-15 Crops by Test Sample Count:")
crop_df.head(15)
"""),
        ("code", """
fig_dir = resolve_path("reports/figures")
for fname in [
    "cnn_training_curves.png",
    "cnn_actual_vs_predicted_and_residuals.png",
    "cnn_interpretability_ig_and_saliency.png",
    "cnn_modality_ablation.png",
]:
    display(Image(filename=str(fig_dir / fname)))
"""),
    ],
}


def main(only_prefixes: list[str] | None = None) -> None:
    for rel_path, cells in NOTEBOOKS.items():
        if only_prefixes and not any(Path(rel_path).name.startswith(p) for p in only_prefixes):
            continue
        out = PROJECT_ROOT / rel_path
        out.parent.mkdir(parents=True, exist_ok=True)
        nb = _make_nb(cells)
        with open(out, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
    print("Notebook generation complete.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Optional filename prefixes like 07_ 08_ 09_")
    args = parser.parse_args()
    main(only_prefixes=args.only)

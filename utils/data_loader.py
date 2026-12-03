import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load evaluation results
def load_evaluation_data():
    final_comparison = pd.read_csv(DATA_DIR / "final_comparison.csv")
    model_results = pd.read_csv(DATA_DIR / "model_results.csv")
    model_results_5models = pd.read_csv(DATA_DIR / "model_results_5models.csv")
    ablation = pd.read_csv(DATA_DIR / "ablation.csv")

    return {
        "final_comparison": final_comparison,
        "model_results": model_results,
        "model_results_5models": model_results_5models,
        "ablation": ablation
    }

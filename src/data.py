import pandas as pd
from pathlib import Path

BASE_PATH = Path("/home/sagemaker-user/mle_sagemaker_project")

def load_split(split: str):
    """
    split: train | val | test
    """
    X = pd.read_csv(BASE_PATH / f"data/processed/X_{split}.csv")
    y = pd.read_csv(BASE_PATH / f"data/processed/y_{split}.csv").squeeze()
    return X, y

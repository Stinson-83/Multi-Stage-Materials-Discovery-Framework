import pandas as pd
import os

def load_system_dataset(path="thermoelectric_materials.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)

    # Basic cleaning
    df = df.dropna(subset=["composition", "zT"])
    df["composition"] = df["composition"].str.replace(" ", "")
    df["zT"] = pd.to_numeric(df["zT"], errors="coerce")
    df = df.dropna(subset=["zT"])

    return df
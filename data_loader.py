import pandas as pd
from pathlib import Path


def load_arrivals():
    path = Path(__file__).parent / "data" / "nepal_tourist_arrivals_1964_2024.csv"
    df = pd.read_csv(path)
    return df, df["year"].values, df["arrivals"].values

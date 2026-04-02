# src/vocal_pd/data/metadata_loader.py
from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_demographics_excel(xlsx_path: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path)
    df.columns = df.columns.astype(str).str.strip()
    return df


def load_mfcc_sheet(xlsx_path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    df.columns = df.columns.astype(str).str.strip()
    return df
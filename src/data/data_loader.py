"""Load CSV, Excel, Stata, SPSS or Parquet files."""
from pathlib import Path
import pandas as pd


def load_data(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Edit the config data_path.")
    readers = {".csv": pd.read_csv, ".xlsx": pd.read_excel, ".xls": pd.read_excel,
               ".dta": pd.read_stata, ".sav": pd.read_spss, ".parquet": pd.read_parquet}
    if path.suffix.lower() not in readers:
        raise ValueError(f"Unsupported file format: {path.suffix}")
    # For SPSS install pyreadstat; for Parquet install pyarrow; for .xls install xlrd.
    df = readers[path.suffix.lower()](path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
    return df

"""Export research tables from actual experiment outputs."""
from pathlib import Path
import pandas as pd


def export_table(df,directory,name="results",digits=4):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    df.to_csv(directory/f"{name}.csv",index=False)
    df.to_excel(directory/f"{name}.xlsx",index=False)
    # Escape LaTeX-special characters in data and column names.
    (directory/f"{name}.tex").write_text(df.to_latex(index=False,escape=True,float_format=lambda x:f"{x:.{digits}f}"))

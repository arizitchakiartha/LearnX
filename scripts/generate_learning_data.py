"""Generate deterministic synthetic data for learning and software verification."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate(path="data/raw/research_data.csv", n=600, seed=42):
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(size=(3, n))
    category = rng.choice(["A", "B", "C"], n)
    outcome = 3 + 1.5*x1 - .8*x2 + .7*x3**2 + (category == "B") + rng.normal(0, .8, n)
    # Two targets share a generating process; never use either to predict the other.
    labels = (outcome > 3.5).astype(int)
    df = pd.DataFrame(dict(date=pd.date_range("2020-01-01", periods=n, freq="D"),
        group_id=rng.choice([f"G{i:02d}" for i in range(12)], n), category=category,
        feature_1=x1, feature_2=x2, feature_3=x3, outcome=outcome, class_label=labels))
    df.loc[rng.choice(n, 20, replace=False), "feature_1"] = np.nan
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df

if __name__ == "__main__":
    generate(); print("Created data/raw/research_data.csv (synthetic)")

"""Quick reference: common research libraries and reproducibility helper."""
import random
import numpy as np  # Numerical arrays and calculations
import pandas as pd  # Tabular data
import scipy.stats as stats  # Statistical hypothesis tests
import statsmodels.api as sm  # Statistical modelling
import sklearn  # Machine learning
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # Plotting
import seaborn as sns  # Statistical plots
import joblib  # Saving trained models


def set_seed(seed=42):
    # For PyTorch experiments also call torch.manual_seed(seed).
    random.seed(seed)
    np.random.seed(seed)

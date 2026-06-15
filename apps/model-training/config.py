"""
Central configuration for the model-training pipeline.
All tuneable values live here; nothing is hardcoded in train.py.
"""
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "model"

# ---------------------------------------------------------------------------
# NOAA GSOD data source
# Publicly available — no API key required.
# URL pattern: https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/{station}.csv
# ---------------------------------------------------------------------------
NOAA_BASE_URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access"

# Station IDs: Atlantic / European coastal stations with good SLP coverage.
# Format: USAF-WBAN
STATIONS: list[str] = [
    "085360-99999",  # Lisbon / Humberto Delgado Airport, PT
    "085450-99999",  # Faro Airport, PT (southern coast)
    "083820-99999",  # Porto / Francisco Sá Carneiro Airport, PT
    "084670-99999",  # Ponta Delgada, Azores, PT  (mid-Atlantic)
    "085800-99999",  # Funchal, Madeira, PT        (Atlantic island)
]

YEARS: list[int] = list(range(2018, 2025))  # 7 years of daily data

# ---------------------------------------------------------------------------
# NOAA sentinel values that represent missing data
# ---------------------------------------------------------------------------
NOAA_MISSING: dict[str, float] = {
    "TEMP":  9999.9,
    "DEWP":  9999.9,
    "SLP":   9999.9,
    "STP":   9999.9,
    "VISIB": 999.9,
    "WDSP":  999.9,
    "MXSPD": 999.9,
    "GUST":  999.9,
    "MAX":   9999.9,
    "MIN":   9999.9,
    "PRCP":  99.99,
    "SNDP":  999.9,
}

# ---------------------------------------------------------------------------
# Feature / target definition
# ---------------------------------------------------------------------------
TARGET_COL = "SLP"  # Mean Sea-Level Pressure (hPa) — the regression target

FEATURE_COLS: list[str] = [
    "TEMP",    # Mean temperature (°F)
    "DEWP",    # Mean dew point (°F)
    "STP",     # Mean station pressure (hPa)
    "VISIB",   # Mean visibility (miles)
    "WDSP",    # Mean wind speed (knots)
    "MXSPD",   # Maximum sustained wind speed (knots)
    "MAX",     # Maximum temperature (°F)
    "MIN",     # Minimum temperature (°F)
    "PRCP",    # Precipitation (inches)
    # Engineered features added during preprocessing:
    "TEMP_RANGE",   # MAX - MIN
    "MONTH",        # Seasonality signal
    "DAY_OF_YEAR",  # Finer seasonal signal
]

# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------
VALIDATION_YEAR = 2024   # Hold out the most recent year as validation set

# ---------------------------------------------------------------------------
# XGBoost hyperparameters  (baseline — will be logged to MLflow)
# ---------------------------------------------------------------------------
@dataclass
class XGBParams:
    n_estimators:     int   = 500
    max_depth:        int   = 6
    learning_rate:    float = 0.05
    subsample:        float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int   = 3
    reg_alpha:        float = 0.1   # L1
    reg_lambda:       float = 1.0   # L2
    random_state:     int   = 42
    n_jobs:           int   = -1
    early_stopping_rounds: int = 30

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


XGB_PARAMS = XGBParams()

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_EXPERIMENT = "noaa-slp-prediction"
MLFLOW_MODEL_NAME = "noaa-slp-xgboost"
MLFLOW_TRACKING_URI = "sqlite:///mlruns.db"  # local file-based backend; swap for remote URI in prod

"""
NOAA GSOD data fetching and preprocessing.

Downloads daily weather summaries for configured stations/years,
cleans sentinel missing values, engineers features, and returns
train/validation DataFrames ready for modelling.
"""
import io
import logging
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    DATA_DIR,
    FEATURE_COLS,
    NOAA_BASE_URL,
    NOAA_MISSING,
    STATIONS,
    TARGET_COL,
    VALIDATION_YEAR,
    YEARS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTTP client with retry logic
# ---------------------------------------------------------------------------
def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _fetch_station_year(
    session: requests.Session,
    station: str,
    year: int,
    cache_dir: Path,
) -> pd.DataFrame | None:
    """Return a DataFrame for one station/year, using a local cache when available."""
    cache_path = cache_dir / f"{station}_{year}.csv"

    if cache_path.exists():
        logger.debug("Cache hit: %s", cache_path.name)
        return pd.read_csv(cache_path, low_memory=False)

    url = f"{NOAA_BASE_URL}/{year}/{station}.csv"
    try:
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)
        logger.info("Downloaded %s/%s", year, station)
        time.sleep(0.25)  # polite rate limiting
        return pd.read_csv(io.BytesIO(resp.content), low_memory=False)
    except requests.HTTPError as exc:
        if exc.response.status_code == 404:
            logger.warning("No data for %s/%s (404)", year, station)
        else:
            logger.error("HTTP error for %s/%s: %s", year, station, exc)
        return None
    except requests.RequestException as exc:
        logger.error("Request failed for %s/%s: %s", year, station, exc)
        return None


def fetch_raw(cache_dir: Path | None = None) -> pd.DataFrame:
    """Download all configured station/year combinations and concatenate."""
    cache_dir = cache_dir or DATA_DIR / "raw"
    cache_dir.mkdir(parents=True, exist_ok=True)

    session = _build_session()
    frames: list[pd.DataFrame] = []

    for year in YEARS:
        for station in STATIONS:
            df = _fetch_station_year(session, station, year, cache_dir)
            if df is not None and not df.empty:
                df["STATION_ID"] = station
                frames.append(df)

    if not frames:
        raise RuntimeError("No data downloaded. Check network connectivity and station IDs.")

    raw = pd.concat(frames, ignore_index=True)
    logger.info("Raw dataset: %d rows from %d station-year pairs", len(raw), len(frames))
    return raw


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def _replace_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """Replace NOAA sentinel missing values with NaN."""
    df = df.copy()
    for col, sentinel in NOAA_MISSING.items():
        if col in df.columns:
            df[col] = df[col].replace(sentinel, float("nan"))
    return df


def _strip_flag_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    NOAA appends a flag character to MAX, MIN, PRCP values (e.g. "72.3*").
    Strip the flag and cast to float.
    """
    for col in ("MAX", "MIN", "PRCP"):
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(r"[^0-9.\-]", "", regex=True)
                .replace("", float("nan"))
                .astype(float)
            )
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    date_col = "DATE" if "DATE" in df.columns else "date"
    df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df["MONTH"] = df["_date"].dt.month
    df["DAY_OF_YEAR"] = df["_date"].dt.day_of_year
    df["TEMP_RANGE"] = df["MAX"] - df["MIN"]

    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_and_preprocess() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full pipeline: download → clean → engineer → split.

    Returns:
        train_df: rows from years < VALIDATION_YEAR
        val_df:   rows from VALIDATION_YEAR
    """
    raw = fetch_raw()

    df = (
        raw
        .pipe(_strip_flag_columns)
        .pipe(_replace_sentinels)
        .pipe(_engineer_features)
    )

    # Keep only the columns we need
    keep = [TARGET_COL] + FEATURE_COLS + ["_date", "STATION_ID"]
    available = [c for c in keep if c in df.columns]
    df = df[available].copy()

    # Drop rows missing the target or all features
    df.dropna(subset=[TARGET_COL], inplace=True)

    feature_cols_present = [c for c in FEATURE_COLS if c in df.columns]
    df.dropna(subset=feature_cols_present, how="all", inplace=True)

    # Impute remaining feature NaNs with column median (per station robustness)
    for col in feature_cols_present:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    # Train / validation split on year
    train_df = df[df["_date"].dt.year < VALIDATION_YEAR].copy()
    val_df   = df[df["_date"].dt.year == VALIDATION_YEAR].copy()

    logger.info(
        "Split → train: %d rows (%d–%d) | val: %d rows (%d)",
        len(train_df), YEARS[0], VALIDATION_YEAR - 1,
        len(val_df), VALIDATION_YEAR,
    )
    return train_df, val_df

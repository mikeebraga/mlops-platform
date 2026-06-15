"""
Phase 1 — Baseline training pipeline.

Trains an XGBoost regressor to predict mean sea-level pressure (SLP)
from NOAA Global Surface Summary of Day (GSOD) meteorological features.

Usage:
    python train.py [--experiment-name NAME] [--run-name NAME] [--register]

MLflow tracks parameters, metrics, plots, and optionally registers the model.
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe inside containers
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from config import (
    FEATURE_COLS,
    MLFLOW_EXPERIMENT,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    TARGET_COL,
    XGB_PARAMS,
)
from data import load_and_preprocess

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _plot_feature_importance(model: XGBRegressor, feature_names: list[str]) -> Path:
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_vals  = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(sorted_names[::-1], sorted_vals[::-1], color="#2196F3", edgecolor="none")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlabel("Feature Importance (gain)", fontsize=10)
    ax.set_title("XGBoost Feature Importances — SLP Prediction", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    out = Path("/tmp/feature_importance.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, split: str) -> Path:
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].scatter(y_pred, residuals, alpha=0.3, s=6, color="#FF5722")
    axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_xlabel("Predicted SLP (hPa)")
    axes[0].set_ylabel("Residual (hPa)")
    axes[0].set_title(f"Residuals vs Predicted ({split})")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(residuals, bins=60, color="#9C27B0", edgecolor="none", alpha=0.8)
    axes[1].set_xlabel("Residual (hPa)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residual Distribution ({split})")
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.suptitle("SLP Prediction — Residual Analysis", fontsize=11, fontweight="bold")
    plt.tight_layout()

    out = Path(f"/tmp/residuals_{split}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, split: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.2, s=5, color="#009688")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "k--", linewidth=0.8, label="Perfect fit")
    ax.set_xlabel("Actual SLP (hPa)")
    ax.set_ylabel("Predicted SLP (hPa)")
    ax.set_title(f"Actual vs Predicted SLP ({split})")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    out = Path(f"/tmp/actual_vs_predicted_{split}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(
    experiment_name: str = MLFLOW_EXPERIMENT,
    run_name: str | None = None,
    register_model: bool = False,
) -> str:
    """
    Full training run. Returns the MLflow run_id.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)

    logger.info("Loading and preprocessing NOAA GSOD data …")
    train_df, val_df = load_and_preprocess()

    feature_cols = [c for c in FEATURE_COLS if c in train_df.columns]

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET_COL].values
    X_val   = val_df[feature_cols].values
    y_val   = val_df[TARGET_COL].values

    logger.info(
        "Features: %d | Train samples: %d | Val samples: %d",
        len(feature_cols), len(X_train), len(X_val),
    )

    params = XGB_PARAMS.to_dict()
    early_stopping_rounds = params.pop("early_stopping_rounds")

    model = XGBRegressor(
        **params,
        tree_method="hist",         # fast histogram method; works on ARM64
        device="cpu",
        eval_metric="rmse",
    )

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s", run_id)

        # Log parameters
        mlflow.log_params({**params, "early_stopping_rounds": early_stopping_rounds})
        mlflow.log_params({
            "features":        feature_cols,
            "n_features":      len(feature_cols),
            "target":          TARGET_COL,
            "train_samples":   len(X_train),
            "val_samples":     len(X_val),
            "dataset":         "NOAA GSOD",
        })

        # Fit
        logger.info("Training XGBoost model …")
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=early_stopping_rounds,
            verbose=50,
        )

        best_iteration = model.best_iteration
        mlflow.log_param("best_iteration", best_iteration)

        # Evaluate
        train_metrics = compute_metrics(y_train, model.predict(X_train))
        val_metrics   = compute_metrics(y_val,   model.predict(X_val))

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"val_{k}":   v for k, v in val_metrics.items()})

        logger.info(
            "Train  → RMSE: %.4f | MAE: %.4f | R²: %.4f",
            train_metrics["rmse"], train_metrics["mae"], train_metrics["r2"],
        )
        logger.info(
            "Val    → RMSE: %.4f | MAE: %.4f | R²: %.4f",
            val_metrics["rmse"], val_metrics["mae"], val_metrics["r2"],
        )

        # Plots
        fi_path  = _plot_feature_importance(model, feature_cols)
        res_path = _plot_residuals(y_val, model.predict(X_val), "val")
        avp_path = _plot_actual_vs_predicted(y_val, model.predict(X_val), "val")

        mlflow.log_artifact(str(fi_path),  artifact_path="plots")
        mlflow.log_artifact(str(res_path), artifact_path="plots")
        mlflow.log_artifact(str(avp_path), artifact_path="plots")

        # Log feature schema as a tag for downstream serving
        mlflow.set_tags({
            "feature_cols": ",".join(feature_cols),
            "target_col":   TARGET_COL,
            "model_type":   "XGBRegressor",
            "domain":       "climate/meteorology",
        })

        # Log model
        signature = mlflow.models.infer_signature(X_train, model.predict(X_train))

        model_info = mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="model",
            signature=signature,
            input_example=pd.DataFrame(X_train[:5], columns=feature_cols),
            registered_model_name=MLFLOW_MODEL_NAME if register_model else None,
        )

        logger.info("Model logged: %s", model_info.model_uri)

        # Save locally as well (useful for offline / container runs)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(MODEL_DIR / "xgboost_slp_baseline.json")
        mlflow.log_artifact(str(MODEL_DIR / "xgboost_slp_baseline.json"), artifact_path="model_json")

    logger.info("Run complete. run_id=%s", run_id)
    return run_id


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SLP prediction model with MLflow tracking.")
    parser.add_argument("--experiment-name", default=MLFLOW_EXPERIMENT)
    parser.add_argument("--run-name",        default="baseline-xgboost")
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register the model in the MLflow Model Registry after training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        register_model=args.register,
    )

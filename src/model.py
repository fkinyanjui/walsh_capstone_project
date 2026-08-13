"""Training and scoring utilities for the Q4 champion models."""

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "Kenya_20_Companies_Financial_Ratio_Analysis_2015_2024_Complete_Final.csv"
)

FEATURE_COLUMNS = [
    "Current Ratio",
    "Quick Ratio",
    "debt_to_assets",
    "Asset Turnover",
    "Asset Coverage",
    "Gross Margin (%)",
    "Operating Margin (%)",
    "ROA (%)",
]

SOURCE_NUMERIC_COLUMNS = [
    "Fiscal Year",
    "Non-current Liabilities",
    "Current Liabilities",
    "Total Assets",
    "Net Income / PAT",
    *[column for column in FEATURE_COLUMNS if column != "debt_to_assets"],
]


def _to_numeric(series: pd.Series) -> pd.Series:
    """Parse numeric values, including the comma-formatted source columns."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False), errors="coerce"
    )


def load_financial_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load source data and create the Q4 feature and outcome columns."""
    data = pd.read_csv(data_path)
    required_columns = {
        "Ticker",
        "Company",
        "Fiscal Year",
        "Non-current Liabilities",
        "Current Liabilities",
        "Total Assets",
        "Net Income / PAT",
        *[column for column in FEATURE_COLUMNS if column != "debt_to_assets"],
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(f"The source data is missing columns: {', '.join(missing_columns)}")

    for column in SOURCE_NUMERIC_COLUMNS:
        data[column] = _to_numeric(data[column])

    data = data.sort_values(["Ticker", "Fiscal Year"]).copy()
    data["debt_to_assets"] = (
        data["Non-current Liabilities"] + data["Current Liabilities"]
    ) / data["Total Assets"]
    data["next_year_roa_pct"] = data.groupby("Ticker")["ROA (%)"].shift(-1) * 100
    data["next_year_net_income"] = data.groupby("Ticker")["Net Income / PAT"].shift(-1)
    data["future_distress"] = np.where(
        data["next_year_net_income"].notna(),
        (data["next_year_net_income"] < 0).astype(int),
        np.nan,
    )
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    return data


def train_champion_models(data: pd.DataFrame) -> tuple[dict[str, Pipeline], dict[str, int]]:
    """Fit the Q4 conventional winners on all historical rows with known outcomes."""
    model_data = data.dropna(subset=["next_year_roa_pct", "future_distress"]).copy()
    if model_data.empty:
        raise ValueError("No company-years with known next-year outcomes are available.")
    if model_data["future_distress"].nunique() < 2:
        raise ValueError("The distress model requires both outcome classes in the training data.")

    features = model_data[FEATURE_COLUMNS]
    roa_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    distress_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced", max_iter=2_000, random_state=42
                ),
            ),
        ]
    )
    roa_model.fit(features, model_data["next_year_roa_pct"])
    distress_model.fit(features, model_data["future_distress"].astype(int))

    metadata = {
        "training_rows": len(model_data),
        "first_fiscal_year": int(model_data["Fiscal Year"].min()),
        "last_fiscal_year": int(model_data["Fiscal Year"].max()),
    }
    return {"roa": roa_model, "distress": distress_model}, metadata


def score_financial_ratios(
    models: Mapping[str, Pipeline], ratios: Mapping[str, float]
) -> dict[str, float]:
    """Return the selected models' next-year predictions for one company-year."""
    missing_features = [column for column in FEATURE_COLUMNS if column not in ratios]
    if missing_features:
        raise ValueError(f"Missing feature values: {', '.join(missing_features)}")

    feature_frame = pd.DataFrame([{column: ratios[column] for column in FEATURE_COLUMNS}])
    if not np.isfinite(feature_frame.to_numpy(dtype=float)).all():
        raise ValueError("All financial-ratio inputs must be finite numbers.")

    return {
        "predicted_roa_pct": float(models["roa"].predict(feature_frame)[0]),
        "distress_probability": float(models["distress"].predict_proba(feature_frame)[0, 1]),
    }
"""Simple Linear Regression workflow for Kelompok 7 Week 13 deployment.

The workflow follows the project report's temporal design:
- feature: Selected_Crime_Rate in year t
- target: Selected_Crime_Rate in year t+1
- train: 2022 -> 2023
- validation: 2023 -> 2024
- test: 2024 -> 2025
- final refit for illustrative 2026 projection: all valid adjacent-year pairs

This is implemented from the methodology/results described in the report. The
uploaded revised notebook contains the master-data construction, clustering,
classification, and time-series sections, but does not include SLR code cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REQUIRED_COLUMNS = {
    "Place_FIPS",
    "Year",
    "State",
    "City",
    "Selected_Crime_Rate",
}

REPORT_BENCHMARKS = pd.DataFrame(
    [
        {"Model": "Simple Linear Regression", "Validation_MAE": 429.223, "Test_MAE": 472.558, "Test_RMSE": 5847.717, "Test_R2": 0.745},
        {"Model": "Multiple Linear Regression", "Validation_MAE": 449.617, "Test_MAE": 514.615, "Test_RMSE": 6071.360, "Test_R2": 0.725},
        {"Model": "Persistence", "Validation_MAE": 455.067, "Test_MAE": 519.169, "Test_RMSE": 6847.819, "Test_R2": 0.650},
        {"Model": "Polynomial Regression (degree 2)", "Validation_MAE": 497.886, "Test_MAE": 574.352, "Test_RMSE": 7809.275, "Test_R2": 0.545},
    ]
)


@dataclass
class EvaluationResult:
    model: LinearRegression
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_metrics: Dict[str, float]
    validation_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    validation_persistence_mae: float
    test_persistence_mae: float


def _normalise_fips(values: pd.Series) -> pd.Series:
    """Keep Census Place FIPS as seven-character text, including leading zeroes."""
    s = values.astype("string").str.strip()
    s = s.mask(values.isna() | s.isin(["", "<NA>", "nan", "None"]))
    s = s.str.replace(r"\.0$", "", regex=True)
    s = s.str.replace(r"[^0-9]", "", regex=True)
    return s.str.zfill(7)


def prepare_master(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Pastikan memakai Master_Dataset.csv final (89 kolom) dari kelompok."
        )

    df = raw.copy()
    df["Place_FIPS"] = _normalise_fips(df["Place_FIPS"])
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Selected_Crime_Rate"] = pd.to_numeric(df["Selected_Crime_Rate"], errors="coerce")
    df = df.loc[df["Year"].isin([2022, 2023, 2024, 2025])].copy()
    df["Year"] = df["Year"].astype(int)

    if df["Place_FIPS"].isna().any() or df["Place_FIPS"].eq("").any():
        raise ValueError("Terdapat Place_FIPS kosong atau tidak valid.")
    if df.duplicated(["Place_FIPS", "Year"]).any():
        examples = df.loc[df.duplicated(["Place_FIPS", "Year"], keep=False), ["Place_FIPS", "Year"]].head(5)
        raise ValueError(
            "Kunci Place_FIPS-Year tidak unik. Periksa duplikasi Master Dataset. Contoh: "
            + examples.to_string(index=False)
        )
    return df.sort_values(["Place_FIPS", "Year"]).reset_index(drop=True)


def build_temporal_pairs(master: pd.DataFrame) -> pd.DataFrame:
    source = master[["Place_FIPS", "State", "City", "Year", "Selected_Crime_Rate"]].copy()
    left = source.rename(
        columns={"Year": "Feature_Year", "Selected_Crime_Rate": "Current_Selected_Crime_Rate"}
    )
    left["Target_Year"] = left["Feature_Year"] + 1
    right = source[["Place_FIPS", "Year", "Selected_Crime_Rate"]].rename(
        columns={"Year": "Target_Year", "Selected_Crime_Rate": "Next_Year_Selected_Crime_Rate"}
    )
    pairs = left.merge(
        right,
        on=["Place_FIPS", "Target_Year"],
        how="inner",
        validate="one_to_one",
    )
    pairs = pairs.loc[
        pairs["Current_Selected_Crime_Rate"].notna()
        & pairs["Next_Year_Selected_Crime_Rate"].notna()
    ].copy()
    pairs = pairs.loc[
        np.isfinite(pairs["Current_Selected_Crime_Rate"].astype(float))
        & np.isfinite(pairs["Next_Year_Selected_Crime_Rate"].astype(float))
    ].copy()
    pairs = pairs.loc[
        pairs["Current_Selected_Crime_Rate"].ge(0)
        & pairs["Next_Year_Selected_Crime_Rate"].ge(0)
    ].copy()
    pairs["Target_Year"] = pairs["Target_Year"].astype(int)
    return pairs.sort_values(["Target_Year", "Place_FIPS"]).reset_index(drop=True)


def _predict_nonnegative(model: LinearRegression, x: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=float).reshape(-1)
    frame = pd.DataFrame({"Current_Selected_Crime_Rate": values})
    return np.maximum(0.0, model.predict(frame))


def _metrics(actual: pd.Series | np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
        "Observations": int(len(y)),
    }


def evaluate_slr(master: pd.DataFrame) -> EvaluationResult:
    pairs = build_temporal_pairs(master)
    train = pairs.loc[pairs["Target_Year"].eq(2023)].copy()
    validation = pairs.loc[pairs["Target_Year"].eq(2024)].copy()
    test = pairs.loc[pairs["Target_Year"].eq(2025)].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(
            "Pasangan tahun 2022→2023, 2023→2024, dan 2024→2025 harus tersedia. "
            "Periksa cakupan tahun dan nilai Selected_Crime_Rate pada CSV."
        )

    x_train = train[["Current_Selected_Crime_Rate"]].astype(float)
    y_train = train["Next_Year_Selected_Crime_Rate"].astype(float)
    model = LinearRegression()
    model.fit(x_train, y_train)

    p_train = _predict_nonnegative(model, x_train.to_numpy())
    p_val = _predict_nonnegative(model, validation["Current_Selected_Crime_Rate"])
    p_test = _predict_nonnegative(model, test["Current_Selected_Crime_Rate"])

    train_metrics = _metrics(y_train, p_train)
    val_metrics = _metrics(validation["Next_Year_Selected_Crime_Rate"], p_val)
    test_metrics = _metrics(test["Next_Year_Selected_Crime_Rate"], p_test)
    val_persistence = mean_absolute_error(
        validation["Next_Year_Selected_Crime_Rate"],
        validation["Current_Selected_Crime_Rate"],
    )
    test_persistence = mean_absolute_error(
        test["Next_Year_Selected_Crime_Rate"],
        test["Current_Selected_Crime_Rate"],
    )

    train = train.assign(Predicted_Rate=p_train, Residual=train["Next_Year_Selected_Crime_Rate"].to_numpy() - p_train)
    validation = validation.assign(Predicted_Rate=p_val, Residual=validation["Next_Year_Selected_Crime_Rate"].to_numpy() - p_val)
    test = test.assign(Predicted_Rate=p_test, Residual=test["Next_Year_Selected_Crime_Rate"].to_numpy() - p_test)

    return EvaluationResult(
        model=model,
        train=train,
        validation=validation,
        test=test,
        train_metrics=train_metrics,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        validation_persistence_mae=float(val_persistence),
        test_persistence_mae=float(test_persistence),
    )


def build_2026_projection(master: pd.DataFrame) -> Tuple[pd.DataFrame, LinearRegression]:
    pairs = build_temporal_pairs(master)
    if pairs.empty:
        raise ValueError("Tidak ada pasangan tahun valid untuk melatih model final.")

    final_model = LinearRegression()
    final_model.fit(
        pairs[["Current_Selected_Crime_Rate"]].astype(float),
        pairs["Next_Year_Selected_Crime_Rate"].astype(float),
    )

    latest = master.loc[master["Year"].eq(2025), [
        "Place_FIPS", "State", "City", "Year", "Selected_Crime_Rate"
    ]].copy()
    latest = latest.loc[latest["Selected_Crime_Rate"].notna()].copy()
    latest["Predicted_Selected_Crime_Rate_2026"] = _predict_nonnegative(
        final_model, latest["Selected_Crime_Rate"].astype(float)
    )
    latest["Prediction_Year"] = 2026
    latest["Model_Status"] = "Exploratory projection; not validated against actual 2026 data"
    return latest.sort_values("Predicted_Selected_Crime_Rate_2026", ascending=False), final_model

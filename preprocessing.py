"""Standalone feature engineering and leak-free preprocessing pipeline for Customer Churn."""

from __future__ import annotations

from functools import partial
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from sklearn.utils.validation import check_is_fitted


EXPECTED_COLUMNS: list[str] = [
    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
    "Last Interaction",
]

CATEGORICAL_COLUMNS: list[str] = [
    "Gender",
    "Subscription Type",
    "Contract Length",
]

BINARY_FLAG_COLUMNS: list[str] = [
    "is_monthly_contract",
    "high_support_flag",
]

NUMERIC_COLUMNS: list[str] = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction",
]

ENGINEERED_COLUMNS: list[str] = [
    "Spend_Per_Month",
    "Spend_Per_Usage",
    "Support_Calls_Per_Month",
    "Payment_Delay_Per_Month",
    "Recency_To_Usage_Ratio",
    "Delay_x_Support",
    "is_monthly_contract",
    "high_support_flag",
]
__all__ = [
    "EXPECTED_COLUMNS",
    "CATEGORICAL_COLUMNS",
    "BINARY_FLAG_COLUMNS",
    "NUMERIC_COLUMNS",
    "ENGINEERED_COLUMNS",
    "ChurnFeatureEngineer",
    "build_preprocessor",
    "build_churn_pipeline",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates leak-free, row-wise behavioral features for churn prediction.

    Parameters
    ----------
    add_behavioral_features : bool, default=True
        If False, only drops CustomerID and normalizes text columns (useful for
        raw-vs-engineered ablation experiments in MLflow).
    support_threshold : float, default=5.0
        Cutoff on `Support Calls` used to raise `high_support_flag`.
    """

    def __init__(
        self,
        add_behavioral_features: bool = True,
        support_threshold: float = 5.0,
    ) -> None:
        self.add_behavioral_features = add_behavioral_features
        self.support_threshold = support_threshold

    def fit(self, X: pd.DataFrame, y=None) -> "ChurnFeatureEngineer":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame.")

        missing = sorted(set(EXPECTED_COLUMNS) - set(X.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        out_cols = list(EXPECTED_COLUMNS)
        if self.add_behavioral_features:
            out_cols.extend(ENGINEERED_COLUMNS)
        self._feature_names_out = np.asarray(out_cols, dtype=object)
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "_feature_names_out")
        return self._feature_names_out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame.")

        missing = sorted(set(EXPECTED_COLUMNS) - set(X.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Strictly select expected columns in canonical order (drops CustomerID and any stray columns)
        df = X[EXPECTED_COLUMNS].copy()


        # Vectorized text cleanup (fast on 440k rows; preserves np.nan for sklearn)
        for col in CATEGORICAL_COLUMNS:
            cleaned = df[col].astype("string").str.strip().str.title()
            cleaned = cleaned.mask(cleaned == "", pd.NA)
            df[col] = cleaned.astype("object").where(cleaned.notna(), np.nan)

        # Coerce all 7 numeric columns in-place (protects raw & engineered modes)
        for col in NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        if not self.add_behavioral_features:
            return df

        tenure_safe = np.maximum(df["Tenure"], 1.0)
        usage_safe = np.maximum(df["Usage Frequency"], 1.0)

        df["Spend_Per_Month"] = df["Total Spend"] / tenure_safe
        df["Spend_Per_Usage"] = df["Total Spend"] / usage_safe
        df["Support_Calls_Per_Month"] = df["Support Calls"] / tenure_safe
        df["Payment_Delay_Per_Month"] = df["Payment Delay"] / tenure_safe
        df["Recency_To_Usage_Ratio"] = df["Last Interaction"] / usage_safe
        df["Delay_x_Support"] = df["Payment Delay"] * df["Support Calls"]

        df["is_monthly_contract"] = np.where(
            df["Contract Length"].isna(),
            np.nan,
            (df["Contract Length"] == "Monthly").astype(float),
        )
        df["high_support_flag"] = np.where(
            df["Support Calls"].isna(),
            np.nan,
            (df["Support Calls"] >= self.support_threshold).astype(float),
        )

        return df


# Top-level selector functions (fully picklable for joblib / MLflow / Azure ML)
def select_continuous_numeric(X: pd.DataFrame) -> list[str]:
    """Selects numerical columns excluding engineered binary flags."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in num_cols if col not in BINARY_FLAG_COLUMNS]


def select_binary_flags(X: pd.DataFrame) -> list[str]:
    """Selects engineered binary flag columns present in X."""
    return [col for col in BINARY_FLAG_COLUMNS if col in X.columns]

# Top-level selector for one-hot mode so is_monthly_contract is not duplicated
def select_non_redundant_binary_flags(X: pd.DataFrame) -> list[str]:
    """Selects binary flags that are not already exact one-hot columns."""
    return [col for col in ["high_support_flag"] if col in X.columns]

def select_categorical_columns(X: pd.DataFrame) -> list[str]:
    """Selects categorical columns present in X."""
    return [col for col in CATEGORICAL_COLUMNS if col in X.columns]


def build_preprocessor(
    add_behavioral_features: bool = True,
    scale_numeric: bool = True,
    categorical_encoding: Literal["onehot", "ordinal"] = "onehot",
) -> ColumnTransformer:
    """Builds a ColumnTransformer tailored to linear, distance, or tree models."""

    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    if categorical_encoding == "onehot":
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            drop="if_binary",
            sparse_output=False,
        )
    elif categorical_encoding == "ordinal":
        # Explicit business order for Subscription Type and Contract Length
        encoder = OrdinalEncoder(
            categories=[
                ["Female", "Male"],
                ["Basic", "Standard", "Premium"],
                ["Monthly", "Quarterly", "Annual"],
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
    else:
        raise ValueError(
            f"Unsupported categorical_encoding '{categorical_encoding}'. "
            "Use 'onehot' or 'ordinal'."
        )

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", encoder),
    ]

    transformers: list[tuple[str, object, object]] = [
        ("num", Pipeline(num_steps), select_continuous_numeric),
        ("cat", Pipeline(cat_steps), select_categorical_columns),
    ]

    # Include binary branch only when behavioral flags are generated
    if add_behavioral_features:
        bin_selector = (
            select_non_redundant_binary_flags
            if categorical_encoding == "onehot"
            else select_binary_flags
        )
        bin_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="most_frequent"))
        ]
        transformers.insert(1, ("bin", Pipeline(bin_steps), bin_selector))
        
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_churn_pipeline(
    model,
    add_behavioral_features: bool = True,
    support_threshold: float = 5.0,
    scale_numeric: bool = True,
    categorical_encoding: Literal["onehot", "ordinal"] = "onehot",
    select_k_best: int | None = None,
    use_pca: bool = False,
    pca_variance: float = 0.95,
    random_state: int = 42,
    mi_n_jobs: int | None = None,
) -> Pipeline:
    """Builds an end-to-end, leak-free preprocessing + classification Pipeline."""

    # Avoid scaling numeric columns twice when pca_scaler will standardize everything
    preprocessor = build_preprocessor(
        add_behavioral_features=add_behavioral_features,
        scale_numeric=False if use_pca else scale_numeric,
        categorical_encoding=categorical_encoding,
    )

    steps: list[tuple[str, object]] = [
        (
            "feature_engineering",
            ChurnFeatureEngineer(
                add_behavioral_features=add_behavioral_features,
                support_threshold=support_threshold,
            ),
        ),
        ("preprocessor", preprocessor),
    ]

    if select_k_best is not None:
        mi_scorer = partial(
            mutual_info_classif,
            random_state=random_state,
            n_jobs=mi_n_jobs,  # Requires scikit-learn >= 1.5
        )
        steps.append(
            (
                "feature_selection",
                SelectKBest(score_func=mi_scorer, k=select_k_best),
            )
        )

    if use_pca:
        # Standardize the entire encoded matrix (numeric, binary, and categorical) before PCA
        steps.append(("pca_scaler", StandardScaler()))
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full")))

    steps.append(("classifier", model))

    return Pipeline(steps)
"""Shared feature contract and trainable transformations for plug-in predictions."""
from datetime import datetime
import math

import numpy as np
import pandas as pd
from ev_data import HISTORY, NUMERIC
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler


SEED = 47
RAW = ["start_local", "station", "port_type", "port_number", "plug_type", "latitude", "longitude"]
CATEGORIES = ["station", "port_type", "port_number", "plug_type", "weekday"]
NUMBERS = NUMERIC


def features(frame):
    """Convert validated local timestamps to calendar variables, with no learned state."""
    result = frame.reindex(columns=RAW[1:] + HISTORY).copy()
    for key in HISTORY:
        result[key] = pd.to_numeric(result[key], errors="raise").astype(float)
    dates = frame["start_local"].dt
    radians = (dates.hour * 60 + dates.minute) * (2 * np.pi / 1440)
    result["weekday"] = dates.day_name()
    result["hour_sin"] = np.sin(radians)
    result["hour_cos"] = np.cos(radians)
    result["weekend"] = (dates.weekday >= 5).astype(float)
    for column in CATEGORIES:
        result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
    return result


def validated(row, known):
    """Parse individual API and CSV records using the same rules."""
    values = {key: str(row[key]).strip() if row.get(key) is not None else "" for key in RAW}
    try:
        start = datetime.strptime(values["start_local"].replace("T", " "), "%Y-%m-%d %H:%M")
        if not 2000 <= start.year <= 2100:
            raise ValueError
    except ValueError:
        raise ValueError("Use a valid California date and time, YYYY-MM-DD HH:MM (2000–2100).") from None
    values["start_local"] = start
    notes = []
    for key, limit in [("latitude", 90), ("longitude", 180)]:
        if not values[key]:
            values[key] = np.nan
            notes.append(f"{key} imputed from training")
            continue
        try:
            number = float(values[key])
        except ValueError:
            raise ValueError(f"{key} must be numeric.") from None
        if not math.isfinite(number) or abs(number) > limit:
            raise ValueError(f"{key} must be between {-limit} and {limit}.")
        values[key] = number
        if not known[key][0] <= number <= known[key][1]:
            notes.append(f"{key} outside training area")
    for key in RAW[1:5]:
        if len(values[key]) > 100:
            raise ValueError(f"{key} exceeds 100 characters.")
        if not values[key]:
            values[key] = np.nan
            notes.append(f"{key} missing")
        elif values[key] not in known[key]:
            notes.append(f"unseen {key}")
    return values, notes


def pipeline(model, scaling="standard", imputation="constant", encoding="onehot",
             basic=False, pca=False, indicator=False, history=True, linear=False):
    encoder = (OneHotEncoder(handle_unknown="ignore", sparse_output=False)
               if encoding == "onehot" else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    cat = Pipeline([("missing", SimpleImputer(strategy=imputation, fill_value="Unknown")),
                    ("encode", encoder)])
    scale = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "none": "passthrough"}[scaling]
    num = Pipeline([("missing", SimpleImputer(strategy="median", add_indicator=indicator, keep_empty_features=True)), ("scale", scale),
                    ("reduce", PCA(n_components=0.95, svd_solver="full") if pca else "passthrough")])
    numbers = NUMBERS[:2] if basic else NUMBERS if history else NUMBERS[:5]
    if linear:
        # Station dummies overlap coordinates, and weekday determines weekend.
        numbers = [k for k in numbers if k not in ("latitude", "longitude", "weekend")]
    prep = ColumnTransformer([("numeric", num, numbers),
                              ("category", cat, CATEGORIES[:4] if basic else CATEGORIES)])
    return Pipeline([("prep", prep), ("model", model)])


class CappedRegressor(RegressorMixin, BaseEstimator):
    """E02 sensitivity check. The upper fence is learned from training labels only."""
    def __init__(self, estimator, rule="iqr"):
        self.rule = rule
        self.estimator = estimator

    def fit(self, X, y):
        low, high = np.quantile(y, [.25, .75])
        if self.rule == "iqr":
            self.bounds_ = (-np.inf, high + 1.5 * (high - low))
        else:
            self.bounds_ = (y.mean() - 3*y.std(), y.mean() + 3*y.std())
        self.estimator_ = clone(self.estimator).fit(X, np.clip(y, *self.bounds_))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

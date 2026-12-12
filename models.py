"""Shared feature contract and trainable transformations for plug-in predictions."""
from datetime import datetime
import math
import re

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
    result["weekend"] = (dates.day_of_week >= 5).astype(float)
    for column in CATEGORIES:
        result[column] = result[column].astype(object).where(result[column].notna(), np.nan)
    return result


def validated(row, known):
    """Parse individual API and CSV records using the same rules."""
    values = {key: str(row[key]).strip() if row.get(key) is not None else "" for key in RAW}
    notes = []
    stamp = values["start_local"].replace("T", " ")
    # Year-last dates use US order when both interpretations are possible.
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d",
                "%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d",
                "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M %p",
                "%m/%d/%Y", "%m-%d-%Y %H:%M", "%d-%m-%Y %H:%M"):
        try:
            start = datetime.strptime(stamp, fmt)
            break
        except ValueError:
            continue
    else:
        raise ValueError("Use a valid California date and time, e.g. 2019-04-08 09:15.")
    if fmt.startswith("%m") and start.day <= 12 and start.day != start.month:
        notes.append("ambiguous date read as month/day")
    if " " not in fmt:
        notes.append("date only, assumed 00:00")
    if not 2011 <= start.year <= 2020:
        notes.append("date outside 2011–2020")
    values["start_local"] = start
    for key in HISTORY:
        value = str(row.get(key) if row.get(key) is not None else "").strip()
        if not value:
            values[key] = np.nan
            continue
        try:
            number = float(value)
        except (ValueError, OverflowError):
            raise ValueError(f"{key} must be numeric.") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{key} must be finite and non-negative.")
        if key == "driver_sessions" and not number.is_integer():
            raise ValueError("driver_sessions must be a whole number.")
        if key in ("driver_long_rate","local_driver") and number > 1:
            raise ValueError(f"{key} must be between 0 and 1.")
        if key.endswith("kwh") and number > 200:
            raise ValueError(f"{key} cannot exceed 200 kWh.")
        if number > 1e9:
            raise ValueError(f"{key} exceeds the supported numeric range.")
        values[key] = number
    if any(pd.isna(values[key]) for key in HISTORY):
        notes.append("missing driver fields imputed")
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
        if key == "port_number" and re.fullmatch(r"\d+\.0+", values[key]):
            values[key] = values[key].split(".")[0]
        choices = {v.casefold():v for v in known[key]}
        values[key] = choices.get(values[key].casefold(), values[key])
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
    blocks = [("numeric", num, numbers)] if numbers else []
    blocks.append(("category", cat, CATEGORIES[:4] if basic else CATEGORIES))
    prep = ColumnTransformer(blocks)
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

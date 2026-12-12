"""Run the supervised experiments and save fitted plug-in pipelines."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import (AdaBoostRegressor, AdaBoostClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score, roc_auc_score,
                             r2_score, make_scorer)
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from ev_data import get_data, prepare, development_folds, station_months, ZONE
from models import pipeline, features, CappedRegressor, SEED, RAW

OUT = Path(__file__).resolve().parent / "results"
TASKS = {"energy": "energy_kwh", "long_stay": "over_two_hours"}


def read_data():
    raw = pd.read_csv(get_data(), dtype="string", encoding="utf-8-sig", low_memory=False)
    data, flags = prepare(raw)
    assert len(data) == 258974 and flags.any(axis=1).sum() == 437
    data["start_local"] = data.start.dt.tz_localize(None)
    train_end = pd.Timestamp("2019-01-01", tz=ZONE)
    test_end = pd.Timestamp("2020-01-01", tz=ZONE)
    dev = data[data.end < train_end].reset_index(drop=True)
    test = data[(data.start >= train_end) & (data.end < test_end)].reset_index(drop=True)
    shift = data[data.start >= test_end].reset_index(drop=True)
    assert dev.end.max() < test.start.min() and test.end.max() < shift.start.min()
    return dev, test, shift


def candidates(task):
    if task == "energy":
        baseline = DummyRegressor(strategy="median")
        simple = LinearRegression()
        tree = DecisionTreeRegressor(random_state=SEED)
        ensemble = AdaBoostRegressor(random_state=SEED)
        boost = HistGradientBoostingRegressor(early_stopping=False, random_state=SEED)
    else:
        baseline = DummyClassifier(strategy="prior")
        simple = LogisticRegression(max_iter=500)
        tree = DecisionTreeClassifier(random_state=SEED)
        ensemble = AdaBoostClassifier(random_state=SEED)
        boost = HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)
    return {
        "baseline": (pipeline(baseline), {}),
        "linear" if task == "energy" else "logistic": (pipeline(simple), {}),
        "tree": (pipeline(tree), [{}, {"model__max_depth": [5, 9], "model__min_samples_leaf": [25]},
                                  {"model__max_depth": [9], "model__min_samples_leaf": [25],
                                   "model__ccp_alpha": [0.005 if task == "energy" else 0.0001]}]),
        "adaboost": (pipeline(ensemble), [{}, {"model__n_estimators": [15, 40],
                                              "model__learning_rate": [0.3, 1.0]}]),
        "histgb": (pipeline(boost, encoding="ordinal"), [{}, {"model__max_leaf_nodes": [12],
                                                            "model__learning_rate": [0.07]}]),
    }


def metrics(task, y, prediction):
    if task == "energy":
        mse = mean_squared_error(y, prediction)
        return dict(mae=mean_absolute_error(y, prediction), mse=mse,
                    rmse=float(np.sqrt(mse)), r2=r2_score(y, prediction))
    label = prediction >= .5
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, label), precision=precision_score(y, label, zero_division=0),
                recall=recall_score(y, label), specificity=float(tn/(tn+fp)),
                f1=f1_score(y, label), auc=roc_auc_score(y, prediction),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def predict(model, x, task):
    if task == "energy":
        return model.predict(x)
    return model.predict_proba(x)[:, 1]


def ablations(x, energy, folds):
    reference = pipeline(LinearRegression())
    cases = {"Reference": reference,
             "E01 most frequent": pipeline(LinearRegression(), imputation="most_frequent"),
             "E02 IQR cap": CappedRegressor(reference),
             "E03 no scaling": pipeline(LinearRegression(), scaling="none"),
             "E03 min-max": pipeline(LinearRegression(), scaling="minmax"),
             "E04 station only": pipeline(LinearRegression(), basic=True),
             "E04 select 12": pipeline(make_pipeline(SelectKBest(f_regression, k=12), LinearRegression())),
             "E05 PCA": pipeline(LinearRegression(), pca=True),
             "Encoding ordinal": pipeline(LinearRegression(), encoding="ordinal")}
    records = []
    for name, model in cases.items():
        result = cross_validate(model, x, energy, cv=folds, scoring="neg_mean_absolute_error",
                                return_estimator=True, error_score="raise")
        scores = -result["test_score"]
        record = {"case": name, "mae": scores.mean(), "std": scores.std()}
        for fitted, (_, validation) in zip(result["estimator"], folds):
            gaps = validation[x.iloc[validation].port_type.isna().to_numpy()]
            if len(gaps) and name in {"Reference", "E01 most frequent"}:
                record["missing_rows"] = len(gaps)
                record["missing_mae"] = mean_absolute_error(energy[gaps], fitted.predict(x.iloc[gaps]))
        if name == "E05 PCA":
            pca = result["estimator"][-1]["prep"].named_transformers_["numeric"]["reduce"]
            record["components"] = pca.n_components_
            record["variance"] = pca.explained_variance_ratio_.sum()
        records.append(record)
    pd.DataFrame(records).to_csv(OUT / "preprocessing.csv", index=False)
    print("Preprocessing comparisons complete", flush=True)


def threshold_study(estimator, x, y, folds):
    results = []
    for fold, (train_rows, valid_rows) in enumerate(folds, start=1):
        fitted = clone(estimator).fit(x.iloc[train_rows], y[train_rows])
        prob = fitted.predict_proba(x.iloc[valid_rows])[:, 1]
        for threshold in np.arange(.25, .76, .05):
            pred = prob >= round(threshold, 2)
            results.append({"fold": fold, "threshold": round(threshold, 2),
                            "macro_f1": f1_score(y[valid_rows], pred, average="macro"),
                            "positive_f1": f1_score(y[valid_rows], pred)})
    pd.DataFrame(results).to_csv(OUT/"threshold_cv.csv",index=False)


def main():
    OUT.mkdir(exist_ok=True)
    dev, test, shift = read_data()
    # A common seeded search sample limits compute. Preserve all nine missing port levels.
    sample = pd.concat([dev[dev.port_type.notna()].sample(n=15000, random_state=SEED),
                        dev[dev.port_type.isna()]]).sort_values("start").reset_index(drop=True)
    folds = [(a, b) for _, a, b in development_folds(sample)]
    assert len(folds) == 5
    for train_rows, val_rows in folds:
        assert sample.end.iloc[train_rows].max() < sample.start.iloc[val_rows].min()
    x = features(sample)
    x_dev, x_test, x_shift = [features(f) for f in (dev, test, shift)]
    ablations(x, sample.energy_kwh.to_numpy(float), folds)
    scale_results = []
    for scale in ["none", "standard", "minmax"]:
        estimator = pipeline(LogisticRegression(max_iter=1000), scaling=scale)
        result = cross_validate(estimator, x, sample.over_two_hours.to_numpy(int),
                                cv=folds, scoring="f1", error_score="raise")
        scale_results.append(dict(scaling=scale, f1=result["test_score"].mean()))
    pd.DataFrame(scale_results).to_csv(OUT/"scaling.csv", index=False)

    score_rows, search_rows, winners = [], [], {}
    known = {key: sorted(dev[key].dropna().unique().tolist()) for key in RAW[1:5]}
    known.update({key:[float(dev[key].min()), float(dev[key].max())] for key in RAW[5:]})
    station_info = dev.groupby("station")[["latitude","longitude"]].median().to_dict("index")
    summary = {"known":known, "stations":station_info, "winners":winners, "rows":len(dev),
               "test":len(test), "shift":len(shift), "sample":len(sample), "seed":SEED}
    predictions = {"actual_energy":test.energy_kwh.to_numpy(float),
                   "actual_long":test.over_two_hours.to_numpy(int)}
    for task, column in TASKS.items():
        dtype = float if task == "energy" else int
        y = sample[column].to_numpy(dtype)
        scoring = "neg_mean_absolute_error" if task == "energy" else make_scorer(f1_score, zero_division=0)
        best_score = -np.inf
        final = {}
        for name, (estimator, grid) in candidates(task).items():
            print("CV",task,name,flush=True)
            search = GridSearchCV(estimator, grid, scoring=scoring, cv=folds, refit=False,
                                  error_score="raise", return_train_score=True)
            search.fit(x,y)
            for i, params in enumerate(search.cv_results_["params"]):
                search_rows.append(dict(task=task, model=name, params=json.dumps(params, sort_keys=True),
                    train_score=abs(search.cv_results_["mean_train_score"][i]),
                    cv_score=abs(search.cv_results_["mean_test_score"][i]),
                    cv_std=search.cv_results_["std_test_score"][i],
                    chosen=i==search.best_index_, seconds=search.cv_results_["mean_fit_time"][i]))
            # Constant baselines are reference rows only. A deployed predictor must use inputs.
            if name != "baseline" and search.best_score_ > best_score:
                best_score = search.best_score_
                winners[task] = name
            final[name] = (estimator.set_params(**search.best_params_),abs(search.best_score_))
        pd.DataFrame(search_rows).to_csv(OUT/"search.csv",index=False)
        if task == "long_stay":
            threshold_study(final[winners[task]][0], x, y, folds)
        for name,(estimator, cv) in final.items():
            print("Full fit",task,name,flush=True)
            start = perf_counter()
            estimator.fit(x_dev,dev[column].to_numpy(dtype))
            fit_time = perf_counter()-start
            path = OUT/f"{task}_{name}.joblib"
            joblib.dump(estimator, path, compress=3)
            model = estimator["model"]
            iterations = getattr(model,"n_iter_",0)
            if hasattr(model,"get_depth"):
                iterations = model.get_depth()
            elif name == "adaboost":
                iterations = len(model.estimators_)
            for period, inputs, data in (("2019",x_test,test),("2020",x_shift,shift)):
                start = perf_counter()
                pred = predict(estimator, inputs, task)
                elapsed = perf_counter()-start
                assert np.isfinite(pred).all()
                scores = metrics(task,data[column].to_numpy(dtype),pred)
                score_rows.append(dict(task=task, model=name, period=period, cv=cv,
                    fit_s=fit_time, predict_ms_per_1k=elapsed*1e6/len(data),
                    size_kb=path.stat().st_size/1024, depth_or_rounds=int(np.max(iterations)), **scores))
                if period=="2019":
                    predictions[task+"_"+name] = pred
    pd.DataFrame(score_rows).to_csv(OUT/"scores.csv",index=False)
    np.savez_compressed(OUT/"evaluation.npz", **predictions)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2), encoding="utf-8")
    print("Winners",winners,flush=True)
    from profiles import cluster
    cluster(station_months(dev), OUT)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

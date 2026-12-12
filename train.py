"""Run the supervised experiments and save fitted plug-in pipelines."""
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import (AdaBoostRegressor, AdaBoostClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score, roc_auc_score,
                             r2_score, make_scorer)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from ev_data import PRIVATE, get_data, prepare, development_folds, station_months, ZONE
from models import pipeline, features, CappedRegressor, SEED, RAW

OUT = Path(__file__).resolve().parent / "results"
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]
TASKS = {"energy": "energy_kwh", "long_stay": "over_two_hours"}


def read_data():
    raw = pd.read_csv(get_data(), dtype="string", encoding="utf-8-sig", low_memory=False)
    data, flags = prepare(raw)
    assert len(data) == 258974 and flags.any(axis=1).sum() == 437
    data = data.drop(columns=PRIVATE)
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
    alpha = .005 if task == "energy" else .0001
    tree_grid = [{}, {"model__max_depth": [3,5,8,12,None],
                      "model__min_samples_leaf": [10,40], "model__ccp_alpha":[0.,alpha]}]
    options = {
        "baseline": (pipeline(baseline), {}),
        "tree": (pipeline(tree), tree_grid),
        "adaboost": (pipeline(ensemble), {"model__n_estimators": [15,50],
                                        "model__learning_rate": [.3,1.]}),
        "histgb": (pipeline(boost, encoding="ordinal"), [{}, {"model__max_leaf_nodes": [12,24],
                        "model__learning_rate": [.05,.1], "model__l2_regularization":[0.,1.]}]),
    }
    if task == "energy":
        options["linear"] = (pipeline(simple, linear=True), {})
        options["ridge"] = (pipeline(Ridge(), linear=True), {"model__alpha": ALPHAS})
    else:
        options["logistic"] = (pipeline(simple), {"model__alpha": ALPHAS})
    return options


def metrics(task, y, prediction, cutoff):
    if task == "energy":
        mse = mean_squared_error(y, prediction)
        return dict(mae=mean_absolute_error(y, prediction), mse=mse,
                    rmse=float(np.sqrt(mse)), r2=r2_score(y, prediction))
    label = prediction >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, label), precision=precision_score(y, label, zero_division=0),
                recall=recall_score(y, label), specificity=float(tn/(tn+fp)),
                f1=f1_score(y, label), auc=roc_auc_score(y, prediction),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def predict(model, x, task):
    if task == "energy":
        return model.predict(x)
    return model.predict_proba(x)[:, 1]


def ablations(x, energy, labels, folds):
    def ridge_case(**kwargs):
        # Coordinates duplicate station dummies and caused extrapolation at unseen stations.
        return pipeline(Ridge(), linear=True, **kwargs)

    reference = ridge_case()
    cases = {
        "Reference": reference,
        "E01 indicator": ridge_case(indicator=True),
        "E01 mode port": ridge_case(imputation="most_frequent"),
        "E02 IQR": CappedRegressor(reference),
        "E02 Z-score": CappedRegressor(reference, "z"),
        "E03 none": ridge_case(scaling="none"),
        "E03 minmax": ridge_case(scaling="minmax"),
        # Original context is categorical only: station, port type, port number and plug.
        "E04 original": ridge_case(basic=True),
        "E04 time": ridge_case(history=False),
        "E04 select 12": pipeline(make_pipeline(SelectKBest(f_regression, k=12), Ridge()), linear=True),
        "E05 PCA": ridge_case(pca=True),
        "Encoding ordinal": ridge_case(encoding="ordinal"),
    }
    # Historical controls are diagnostic only. Neither is eligible for selection.
    diagnostic = pd.DataFrame({
        "year": range(2014, 2014 + len(folds)),
        "unseen_station_rows": [
            (~x.station.iloc[va].isin(x.station.iloc[tr])).sum() for tr, va in folds
        ],
    })
    records, dims = [], []
    for name, model in cases.items():
        result = cross_validate(model, x, energy, cv=folds, scoring="neg_mean_absolute_error",
                                return_estimator=True, error_score="raise")
        scores = -result["test_score"]
        if name in ("Reference", "E05 PCA"):
            kind = "pca" if name == "E05 PCA" else "standard"
            old = pipeline(Ridge(), linear=False, pca=(kind == "pca"))
            old_cv = cross_validate(old, x, energy, cv=folds, scoring="neg_mean_absolute_error",
                                    error_score="raise")
            diagnostic[kind + "_with_coordinates"] = -old_cv["test_score"]
            diagnostic[kind + "_linear"] = scores
        record = dict(case=name, mae=scores.mean(), std=scores.std())
        errors = {"history":[], "port":[]}
        for i,(fitted, (_, val)) in enumerate(zip(result["estimator"], folds)):
            frame=x.iloc[val]
            err=np.abs(energy[val]-fitted.predict(frame))
            for key,col in [("history","driver_sessions"),("port","port_type")]:
                errors[key].extend(err[frame[col].isna().to_numpy()])
            if name=="E05 PCA":
                pca=fitted["prep"].named_transformers_["numeric"]["reduce"]
                dims.append(dict(year=2014+i, components=pca.n_components_,
                                 variance=pca.explained_variance_ratio_.sum()))
        for key,vals in errors.items():
            record[key+"_gaps"]=len(vals)
            record[key+"_gap_mae"]=np.mean(vals)
        records.append(record)
    diagnostic.to_csv(OUT/"ridge_coordinates.csv", index=False)
    pd.DataFrame(records).to_csv(OUT/"preprocessing.csv",index=False)
    pd.DataFrame(dims).to_csv(OUT/"pca.csv",index=False)
    stores=[]
    for scale, name in [("none","E03 none"),("standard","Reference"),("minmax","E03 minmax")]:
        est=pipeline(LogisticRegression(solver="newton-cholesky",max_iter=200), scaling=scale)
        cv=cross_validate(est,x,labels,cv=folds,scoring="roc_auc",error_score="raise")
        stores.append(dict(scaling=scale,ridge_mae=next(r["mae"] for r in records if r["case"]==name),
                           logistic_auc=cv["test_score"].mean()))
    pd.DataFrame(stores).to_csv(OUT/"scaling.csv",index=False)


def threshold_study(estimator,x,y,folds):
    rows=[]
    for year,(tr,va) in enumerate(folds,2014):
        fitted=clone(estimator).fit(x.iloc[tr],y[tr])
        probs=fitted.predict_proba(x.iloc[va])[:,1]
        rows.append(pd.DataFrame(dict(year=year,actual=y[va],probability=probs)))
    oof=pd.concat(rows,ignore_index=True)
    oof.to_csv(OUT/"threshold_cv.csv",index=False)
    curve=[]
    for cutoff in np.arange(1,100)/100:
        label=oof.probability>=cutoff
        curve.append(dict(threshold=cutoff,macro_f1=f1_score(oof.actual,label,average="macro"),
                          positive_f1=f1_score(oof.actual,label)))
    table=pd.DataFrame(curve)
    table.to_csv(OUT/"threshold_curve.csv",index=False)
    return float(table.loc[table.macro_f1.idxmax(),"threshold"])


def studies(task, final, x, y, folds, stages, importance, partial):
    tr,va=folds[-1]
    for rate in [.3,1.]:
        learner=clone(final["adaboost"][0]).set_params(model__n_estimators=50,model__learning_rate=rate)
        learner.fit(x.iloc[tr],y[tr])
        val=learner["prep"].transform(x.iloc[va])
        for n,p in enumerate(learner["model"].staged_predict(val),1):
            error=mean_absolute_error(y[va],p) if task=="energy" else 1-accuracy_score(y[va],p)
            stages.append(dict(task=task,learning_rate=rate,round=n,error=error))
    forest=clone(final["histgb"][0]).fit(x.iloc[tr],y[tr])
    idx=np.random.default_rng(SEED).choice(va,min(len(va),2500),replace=False)
    val=x.iloc[idx].copy()
    scores=permutation_importance(forest,val,y[idx],scoring="neg_mean_absolute_error" if task=="energy"
                                  else "roc_auc",n_repeats=4,random_state=SEED)
    order=np.argsort(-scores.importances_mean)
    for j in order:
        importance.append(dict(task=task,feature=x.columns[j],mean=scores.importances_mean[j],
                               std=scores.importances_std[j]))
    # Brute-force partial dependence in original units on the same validation subset.
    for j in order[:2]:
        key=x.columns[j]
        grid=(val[key].dropna().quantile(np.linspace(.05,.95,16)).unique()
              if pd.api.types.is_numeric_dtype(val[key]) else val[key].dropna().value_counts().head(12).index)
        for value in grid:
            temp=val.copy()
            temp[key]=value
            partial.append(dict(task=task,feature=key,value=value,effect=predict(forest,temp,task).mean()))


def main():
    OUT.mkdir(exist_ok=True)
    dev,test,shift=read_data()
    sample=pd.concat([dev[dev.port_type.notna()].sample(n=40000,random_state=SEED),
                      dev[dev.port_type.isna()]]).sort_values("start",kind="stable").reset_index(drop=True)
    folds=[(a,b) for _,a,b in development_folds(sample)]
    assert len(folds)==5
    for a,b in folds:
        assert sample.end.iloc[a].max()<sample.start.iloc[b].min()
    x=features(sample)
    x_dev,x_test,x_shift=map(features,(dev,test,shift))
    ablations(x,sample.energy_kwh.to_numpy(float),sample.over_two_hours.to_numpy(int),folds)
    print("Preprocessing complete",flush=True)
    stages,importance,partial=[],[],[]
    selected={}
    score_rows, search_rows, winners = [], [], {}
    known = {key: sorted(dev[key].dropna().unique().tolist()) for key in RAW[1:5]}
    known.update({key:[float(dev[key].min()), float(dev[key].max())] for key in RAW[5:]})
    station_info = dev.groupby("station")[["latitude","longitude"]].median().to_dict("index")
    summary = {"known":known, "stations":station_info, "winners":winners, "rows":len(dev),
               "test":len(test), "shift":len(shift), "sample":len(sample), "seed":SEED}
    for task,column in TASKS.items():
        y=sample[column].to_numpy(float if task=="energy" else int)
        scoring="neg_mean_absolute_error" if task=="energy" else "roc_auc"
        best_score=-np.inf
        final=selected[task]={}
        for name,(estimator,grid) in candidates(task).items():
            print("Search",task,name,flush=True)
            opts=dict(scoring=scoring,cv=folds,refit=False,error_score="raise",return_train_score=True)
            searches=[GridSearchCV(estimator,grid,**opts)]
            if name=="histgb":
                # Force the default into the comparison alongside seeded random draws.
                rnd=RandomizedSearchCV(estimator,grid[1],n_iter=5,random_state=SEED,**opts)
                searches=[GridSearchCV(estimator,{},**opts),rnd]
            results=[]
            for search in searches:
                search.fit(x,y)
            if name in {"ridge", "logistic"}:
                # Extend a boundary winner once, using only the same development folds.
                alpha = searches[0].best_params_["model__alpha"]
                if alpha in (ALPHAS[0], ALPHAS[-1]):
                    extra = alpha / 10 if alpha == ALPHAS[0] else alpha * 10
                    extension = GridSearchCV(estimator, {"model__alpha": [extra]}, **opts)
                    searches.append(extension.fit(x, y))
            for search in searches:
                cv=search.cv_results_
                for i,params in enumerate(cv["params"]):
                    results.append(dict(task=task,model=name,params=json.dumps(params,sort_keys=True),
                                        train_score=abs(cv["mean_train_score"][i]),cv_score=abs(cv["mean_test_score"][i]),
                                        cv_std=cv["std_test_score"][i],chosen=False,seconds=cv["mean_fit_time"][i]))
            best=max(searches,key=lambda item:item.best_score_)
            next(r for r in results if json.loads(r["params"])==best.best_params_)["chosen"]=True
            search_rows.extend(results)
            if name!="baseline" and best.best_score_>best_score:
                best_score=best.best_score_
                winners[task]=name
            final[name]=(estimator.set_params(**best.best_params_),abs(best.best_score_))
        studies(task,final,x,y,folds,stages,importance,partial)
        pd.DataFrame(search_rows).to_csv(OUT/"search.csv",index=False)
    for name,rows in [("stages",stages),("importance",importance),("partial",partial)]:
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    cutoff=threshold_study(selected["long_stay"][winners["long_stay"]][0], x,
                           sample.over_two_hours.to_numpy(int), folds)
    summary["threshold"]=cutoff
    print("Locked",winners,cutoff,flush=True)
    predictions={"actual_energy":test.energy_kwh.to_numpy(float),"actual_long":test.over_two_hours.to_numpy(int)}
    for task,column in TASKS.items():
        dtype=float if task=="energy" else int
        final=selected[task]
        for name,(estimator, cv) in final.items():
            print("Full fit",task,name,flush=True)
            start = perf_counter()
            estimator.fit(x_dev,dev[column].to_numpy(dtype))
            fit_time = perf_counter()-start
            path = OUT/f"{task}_{name}.joblib"
            joblib.dump(estimator, path, compress=3)
            if name=="logistic":
                prep=estimator["prep"]
                summary["logistic_center"]=prep.transform(x_dev).mean(axis=0).tolist()
            model = estimator["model"]
            iterations = getattr(model,"n_iter_",0)
            if iterations is None:
                iterations = 0
            if hasattr(model,"get_depth"):
                iterations = model.get_depth()
            elif name == "adaboost":
                iterations = len(model.estimators_)
            for period, inputs, data in (("2019",x_test,test),("2020",x_shift,shift)):
                start = perf_counter()
                pred = predict(estimator, inputs, task)
                elapsed = perf_counter()-start
                assert np.isfinite(pred).all()
                scores = metrics(task,data[column].to_numpy(dtype),pred,cutoff)
                score_rows.append(dict(task=task, model=name, period=period, cv=cv,
                    fit_s=fit_time, predict_ms_per_1k=elapsed*1e6/len(data),
                    size_kb=path.stat().st_size/1024, depth_or_rounds=int(np.max(iterations)), **scores))
                if period=="2019":
                    predictions[task+"_"+name] = pred
    pd.DataFrame(score_rows).to_csv(OUT/"scores.csv",index=False)
    np.savez_compressed(OUT/"evaluation.npz", **predictions)
    from monitoring import drift
    drift(x_test,x_shift,OUT)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2), encoding="utf-8")
    print("Winners",winners,flush=True)
    from profiles import cluster
    cluster(station_months(dev), OUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

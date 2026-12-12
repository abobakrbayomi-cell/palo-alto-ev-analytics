"""Repeated initialization trials and agglomerative comparisons."""
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from models import SEED


def cluster(data, output):
    scaled = StandardScaler().fit_transform(data)
    trials = []
    for k in range(2, 9):
        for init in ("random","k-means++"):
            for seed in range(SEED, SEED+5):
                model = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(scaled)
                trials.append(dict(k=k, init=init, seed=seed, inertia=model.inertia_,
                                   silhouette=silhouette_score(scaled, model.labels_), iterations=model.n_iter_))
    runs = pd.DataFrame(trials)
    runs.to_csv(output/"initialization.csv", index=False)
    avg = runs[runs.init=="k-means++"].groupby("k").silhouette.mean()
    k = int(avg.idxmax())
    pipeline = Pipeline([("scale",StandardScaler()),("model",KMeans(n_clusters=k,n_init=10,random_state=SEED))])
    labels = {"k-means++":pipeline.fit_predict(data)}
    joblib.dump(pipeline, output/"profiles.joblib", compress=3)
    for method in ["ward","average","complete"]:
        labels[method] = AgglomerativeClustering(n_clusters=k,linkage=method).fit_predict(scaled)
    results = []
    for name, assignments in labels.items():
        results.append(dict(method=name, k=k, silhouette=silhouette_score(scaled, assignments),
            davies_bouldin=davies_bouldin_score(scaled, assignments),
            calinski_harabasz=calinski_harabasz_score(scaled, assignments),
            min_size=int(np.bincount(assignments).min())))
    pd.DataFrame(results).to_csv(output/"clustering.csv",index=False)
    data.assign(**labels).to_csv(output/"profiles.csv")
    print("Station-month clustering complete",k)

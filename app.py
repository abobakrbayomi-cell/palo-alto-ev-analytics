"""Local application for Palo Alto EV session predictions and usage profiles."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import base64
import csv
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models import RAW, features, validated

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
LIMIT = 2000


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def read_csv(text):
    if not isinstance(text, str):
        raise ValueError("Expected CSV text.")
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")), strict=True)
    headers = reader.fieldnames or []
    if len(headers) != len(set(headers)):
        raise ValueError("Remove duplicate column names.")
    missing = set(RAW) - set(headers)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Check the number of columns in each CSV row.")
    return rows


def bounded_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {name}.") from None
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be between zero and one.")
    return number


class Analysis:
    def __init__(self):
        self.summary = load("summary.json")
        self.scores = pd.read_csv(OUT / "scores.csv")
        self.models = {}
        for row in self.scores[self.scores.period == 2019].itertuples():
            self.models[row.task, row.model] = joblib.load(OUT / f"{row.task}_{row.model}.joblib")
        self.profiles = pd.read_csv(OUT / "profiles.csv")
        self.cluster_model = joblib.load(OUT / "profiles.joblib")
        self.columns = list(self.cluster_model.feature_names_in_)
        with np.load(OUT / "evaluation.npz") as data:
            self.actual = data["actual_long"]
            self.probs = {name:data["long_stay_" + name] for task,name in self.models if task=="long_stay"}
        self.clusters = {}
        for method in ["k-means++", "ward", "average", "complete"]:
            by_cluster = self.profiles.groupby(method)
            summary = by_cluster[self.columns].mean().round(4)
            summary["count"] = by_cluster.size()
            self.clusters[method] = summary.to_dict("records")
        book = json.loads((ROOT / "Phase_1.ipynb").read_text(encoding="utf-8"))
        self.figures = [base64.b64decode(o["data"]["image/png"]) for c in book["cells"]
                        for o in c.get("outputs",[]) if "image/png" in o.get("data",{})]

    def overview(self):
        return {**self.summary, "scores":json.loads(self.scores.to_json(orient="records")),
                "clusters":self.clusters, "profile_fields":self.columns,
                "cluster_metrics":pd.read_csv(OUT/"clustering.csv").round(4).to_dict("records")}

    def choices(self, body):
        selected = {}
        for task, default in self.summary["winners"].items():
            name = body.get(task,default)
            if not isinstance(name,str) or (task,name) not in self.models:
                raise ValueError(f"Unknown {task} model.")
            selected[task] = name
        threshold = bounded_number(body.get("threshold", .5), "threshold")
        return selected, threshold

    def batch(self, body):
        selected, threshold = self.choices(body)
        rows = read_csv(body["csv"]) if "csv" in body else body.get("rows")
        if not isinstance(rows,list) or not 1 <= len(rows) <= LIMIT:
            raise ValueError(f"Provide between 1 and {LIMIT} records.")
        parsed, indices, output = [], [], []
        for index,row in enumerate(rows):
            result = {"row":index+1}
            output.append(result)
            try:
                if not isinstance(row,dict):
                    raise ValueError("Each row must be a record.")
                clean, notes = validated(row,self.summary["known"])
                parsed.append(clean)
                indices.append(index)
                result["notes"] = ", ".join(notes)
            except ValueError as error:
                result["error"] = str(error)
        if not parsed:
            raise ValueError(output[0]["error"])
        x = features(pd.DataFrame(parsed))
        demand = self.models["energy",selected["energy"]].predict(x)
        probability = self.models["long_stay",selected["long_stay"]].predict_proba(x)[:,1]
        for i, kwh, prob in zip(indices,demand,probability):
            row = output[i]
            row.update(energy_kwh=round(float(kwh),3), probability=round(float(prob),6),
                       long_stay=bool(prob >= threshold))
            if kwh < 0 or kwh > 100:
                row["notes"] = (row["notes"] + " Forecast outside plausible range. Review model and inputs.").strip()
        return dict(models=selected,threshold=threshold,results=output)

    def threshold(self,body):
        selected, cutoff = self.choices(body)
        pred = self.probs[selected["long_stay"]] >= cutoff
        tn,fp,fn,tp = np.bincount(self.actual*2 + pred.astype(int), minlength=4).tolist()
        return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))

    def assign(self,body):
        values = body.get("profile")
        if not isinstance(values,dict) or set(values) != set(self.columns):
            raise ValueError("Supply all six monthly profile fields.")
        try:
            number = float(values["sessions"])
        except (TypeError,ValueError):
            raise ValueError("Invalid session count.") from None
        if not number.is_integer() or not 30 <= number <= 1000000:
            raise ValueError("Use a whole monthly count of at least 30 sessions, up to 1,000,000.")
        record = {"sessions":number}
        for col in self.columns[1:]:
            record[col] = bounded_number(values[col],col)
        if sum(record[k+"_share"] for k in ("morning","afternoon","evening")) > 1.000001:
            raise ValueError("Arrival time shares cannot add up to more than 1.")
        result = self.cluster_model.predict(pd.DataFrame([record],columns=self.columns))
        return {"cluster":int(result[0])}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Keep local requests out of the terminal and support detached startup.
        pass

    def reply(self, data, mime="application/json", status=200):
        payload = data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        files = {"/":("web/index.html","text/html; charset=utf-8"),
                 "/style.css":("web/style.css","text/css"),
                 "/app.js":("web/app.js","text/javascript"),
                 "/sample.csv":("examples/sessions.csv","text/csv")}
        if path in files:
            filename, mime = files[path]
            self.reply((ROOT/filename).read_bytes(),mime)
        elif path == "/api/overview":
            self.reply(self.server.analysis.overview())
        elif path.startswith("/charts/") and path[8:].isdigit() and len(path)==9:
            figures = self.server.analysis.figures
            n = int(path[8:])
            if n < len(figures):
                self.reply(figures[n],"image/png")
            else:
                self.reply({"error":"Unknown chart"}, status=404)
        else:
            self.reply({"error":"Unknown route"},status=404)

    def do_POST(self):
        api = self.server.analysis
        routes = {"/api/predict":api.batch, "/api/threshold":api.threshold, "/api/cluster":api.assign}
        if self.path not in routes:
            self.reply({"error":"Unknown route"},status=404)
            return
        try:
            length = int(self.headers.get("Content-Length",0))
            if not 0 < length <= 1000000:
                raise ValueError("Submit a JSON body up to 1 MB.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body,dict):
                raise ValueError("Request must be a JSON object.")
            self.reply(routes[self.path](body))
        except (ValueError, csv.Error, OverflowError) as exc:
            self.reply({"error": str(exc)},status=400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8000)
    args = parser.parse_args()
    with threadpool_limits(limits=2), ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.analysis = Analysis()
        print(f"Open http://127.0.0.1:{args.port}/",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

"""Exercise real HTTP responses with the shipped pipelines, including byte uploads."""
import base64
import json
import math
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

from models import validated
from app import Analysis, Handler, LocalServer, OUT, ROOT, read_csv

DIR = ROOT/"examples"/"messy"


@pytest.fixture(scope="module")
def request_api():
    with LocalServer(("127.0.0.1",0), Handler) as server:
        server.analysis = Analysis()
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def post(payload, status=200, route="predict"):
            url = f"http://127.0.0.1:{server.server_port}/api/{route}"
            try:
                response = urlopen(Request(url, json.dumps(payload).encode(),
                                      {"Content-Type":"application/json"}), timeout=20)
            except HTTPError as exc:
                response = exc
            with response:
                data = json.load(response)
                assert response.status == status, data
                return data
        try:
            yield post
        finally:
            server.shutdown()
            worker.join()


def upload(api,name,status=200):
    content = base64.b64encode((DIR/(name+".csv")).read_bytes()).decode("ascii")
    return api({"csv_base64":content},status)


EQUIVALENT = ["seconds","iso","case","headers","semicolon","tab",
              "extra","blank_lines","bom_crlf","reordered","windows1252"]
WARNINGS = {"date_only":"00:00", "outside_year":"outside 2011", "unknown":"unseen station",
            "outside_area":"outside training area", "legacy":"driver fields imputed"}
MESSY = {"all_invalid":(0,["valid California","valid California"]),
         "nonfinite":(0,["latitude","finite","finite"]),
         "missing":(1,["valid California"]),
         "extremes":(1,["200 kWh","longitude"]),
         "mixed":(2,["latitude","valid California","driver_long_rate"])}
DATE_CASES = {
    "excel": ["2019-04-08 09:15:00"],
    "slash_dates": ["2019-04-08 09:15:00","2019-04-08 09:15:30","2019-04-08 00:00:00"],
    "dash_dates": ["2019-04-23 09:15:00","2019-04-23 09:15:00","2019-04-04 09:15:00"],
    "ambiguous_date": ["2019-08-04 00:00:00","2019-08-04 09:15:00","2019-08-04 09:15:00"],
}
TRAILING = {"trailing_comma", "trailing_value"}
BAD = {"missing_header":"Missing columns","duplicate":"duplicate"}


def test_fixture_coverage():
    assert {f.stem for f in DIR.glob("*.csv")} == set(EQUIVALENT)|WARNINGS.keys()|MESSY.keys()|BAD.keys()|DATE_CASES.keys()|TRAILING


@pytest.mark.parametrize("name,expected", DATE_CASES.items())
def test_date_variants(request_api, name, expected):
    source, _ = read_csv((DIR/(name+".csv")).read_bytes())
    known = json.loads((OUT/"summary.json").read_text())["known"]
    result = upload(request_api, name)
    assert result["passed"] == len(expected) and result["failed"] == 0
    for raw, stamp, row in zip(source, expected, result["results"], strict=True):
        clean, _ = validated(raw, known)
        assert str(clean["start_local"]) == stamp
        assert ("ambiguous date read as month/day" in row["notes"]) == (name in {"excel","ambiguous_date"})
        assert ("assumed 00:00" in row["notes"]) == stamp.endswith("00:00:00")
        ref = request_api({"rows":[dict(raw, start_local=stamp)]})["results"][0]
        for key in ("energy_kwh","probability","long_stay"):
            assert row[key] == ref[key]


@pytest.mark.parametrize("name", sorted(TRAILING))
def test_trailing_columns(request_api, name):
    result = upload(request_api, name)
    assert result["total"] == 2
    assert all(len(r) == len(result["headers"]) for r in result["cells"])
    first, second = result["results"]
    assert first["row"] == 1 and second["row"] == 2
    assert "energy_kwh" in first
    if name == "trailing_comma":
        assert result["passed"] == 2 and result["failed"] == 0
        assert second == dict(first,row=2)
    else:
        assert result["passed"] == result["failed"] == 1
        assert "number of columns" in second["error"] and "probability" not in second


@pytest.mark.parametrize("name",EQUIVALENT)
def test_equivalent_inputs(request_api,name):
    sample = (ROOT/"examples"/"sessions.csv").read_text()
    ref = request_api({"csv":sample})["results"][0]
    result = upload(request_api,name)
    assert result["passed"]==1 and result["failed"]==0
    assert result["results"]==[ref] and not ref["notes"]
    assert len(result["cells"][0])==len(result["headers"])
    if name=="windows1252":
        assert result["cells"][0][-1]=="Café – test"
    if name=="extra":
        assert result["cells"][0][-1]=="sample, with comma"


@pytest.mark.parametrize("name,warning",WARNINGS.items())
def test_accepted_with_notes(request_api,name,warning):
    result = upload(request_api,name)
    row = result["results"][0]
    assert result["passed"]==1 and "error" not in row and warning in row["notes"]
    assert math.isfinite(row["energy_kwh"]) and 0<=row["probability"]<=1


@pytest.mark.parametrize("name,expected",MESSY.items())
def test_every_row_reported(request_api,name,expected):
    result = upload(request_api,name)
    good,errors = expected
    rows = result["results"]
    assert result["passed"]==good and result["failed"]==len(errors)
    assert len(rows)==len(result["cells"])==result["total"]==good+len(errors)
    assert [r["row"] for r in rows]==list(range(1,len(rows)+1))
    for row,reason in zip(rows[good:],errors):
        assert reason in row["error"] and "probability" not in row
    if name=="missing":
        assert "imputed" in rows[0]["notes"]
    if name=="mixed":
        assert "unseen station" in rows[1]["notes"]


@pytest.mark.parametrize("name,reason",BAD.items())
def test_invalid_headers(request_api,name,reason):
    assert reason in upload(request_api,name,400)["error"]


@pytest.mark.parametrize("column,value",[
    ("driver_sessions",-1),("driver_sessions",1.2),("driver_mean_minutes",-10),
    ("driver_mean_kwh",201),("driver_last_kwh",-2),("driver_long_rate",1.1),
    ("local_driver",2),("local_driver","NaN"),("driver_mean_minutes","inf")])
def test_reject_invalid_history(request_api,column,value):
    row = {"start_local":"2019-04-08",column:value}
    result = request_api({"rows":[row]})
    assert result["failed"]==1 and column in result["results"][0]["error"]


def test_logistic_explanation_and_selection(request_api):
    rows,_ = read_csv((ROOT/"examples"/"sessions.csv").read_bytes())
    result = request_api({"rows":rows[:1],"long_stay":"logistic"})
    why = result["explanation"]
    assert len(why["factors"])==3
    logit = why["base"] + sum(why["factors"].values()) + why["other"]
    assert 1/(1+np.exp(-logit))==pytest.approx(result["results"][0]["probability"],abs=1e-6)
    curve = pd.read_csv(OUT/"threshold_curve.csv")
    assert curve.loc[curve.macro_f1.idxmax(),"threshold"]==result["threshold"]
    selected = request_api({"rows":rows[:1]})["models"]
    grid = pd.read_csv(OUT/"search.csv")
    for task,model in selected.items():
        subset = grid[(grid.task==task)&(grid.model!="baseline")]
        assert subset.sort_values("cv_score",ascending=task=="energy").iloc[0].model==model


def test_identifiers_not_returned(request_api):
    sample=(ROOT/"examples"/"sessions.csv").read_text()
    for field in ["User ID","Driver Postal Code"]:
        assert "personal" in request_api({"csv":field+","+sample},400)["error"]


def test_oversize_and_unknown_model(request_api):
    assert "2000" in request_api({"rows":[{}]*2001},400)["error"]
    assert "Unknown" in request_api({"rows":[{}],"long_stay":"bad"},400)["error"]

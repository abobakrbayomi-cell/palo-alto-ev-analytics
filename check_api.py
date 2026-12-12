"""Run with python check_api.py [port] while app.py is serving locally."""
import json
from pathlib import Path
import sys
from urllib.request import urlopen, Request
from urllib.error import HTTPError

base = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "8000")
def check(path, data=None, expected=200):
    req = Request(base+path, data=None if data is None else json.dumps(data).encode(),
                  headers={"Content-Type":"application/json"})
    try:
        reply = urlopen(req,timeout=10)
    except HTTPError as exc:
        reply = exc
    with reply:
        payload = reply.read()
        assert reply.status == expected, (path,reply.status,payload[:150])
        print(reply.status,path,end=" ")
        if "json" in reply.headers["Content-Type"]:
            result = json.loads(payload)
            print(result.get("error","OK"))
            return result
        print(len(payload),"bytes")
        return payload

info = check("/api/overview")
for path in ["/","/style.css","/app.js"]+[f"/charts/{n}" for n in range(10)]:
    assert check(path)
sample = check("/sample.csv").decode()
pred = check("/api/predict", {"csv":sample})
print(pred["models"],pred["results"][0])
assert "missing" in pred["results"][2]["notes"] and "unseen" in pred["results"][3]["notes"]
bad = (Path(__file__).parent/"examples/mixed.csv").read_text()
mixed = check("/api/predict", {"csv":bad})["results"]
assert mixed[0] == pred["results"][0] and "outside" in mixed[1]["notes"]
assert "latitude" in mixed[2]["error"] and "date" in mixed[3]["error"]
for task in ("energy","long_stay"):
    for item in info["scores"]:
        if item["task"]==task and item["period"]==2019:
            out=check("/api/predict",{"csv":sample,task:item["model"]})
            assert 0 <= out["results"][0]["probability"] <= 1
errors=check("/api/predict",{"rows":[{},{"start_local":"2019-02-02 12:00","latitude":"inf"}]})
assert errors["failed"]==2 and all("error" in r for r in errors["results"])
assert pred["threshold"]==info["threshold"] and pred["models"]==info["winners"]
for body in [{"csv":"a,b"}, {"energy":"no"}, {"threshold":1.4}]:
    check("/api/predict",body,400)
for t in sorted({.35,info['threshold'],.65}):
    d=check("/api/threshold",{"threshold":t})
    assert sum(d[k] for k in ("fp","fn","tp","tn"))==info["test"]
    print(t,d)
profile=dict(zip(info["profile_fields"],[120,.18,.52,.34,.10,1]))
print(check("/api/cluster",{"profile":profile}))
check("/api/cluster",{"profile":dict(profile,morning_share=.97)},400)
print("All checks passed.")

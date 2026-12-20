"""Community Cloud demo, using the fitted pipelines and checks from the local app."""
import csv
import io
import math
import os
from datetime import date, time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pandas as pd
import streamlit as st
from app import Analysis, HISTORY, ROOT

st.set_page_config(page_title="Palo Alto | EV charging", page_icon="⚡", layout="wide")

@st.cache_resource
def load_analysis():
    engine = Analysis()
    return engine, engine.overview()

api, info = load_analysis()
names = {"histgb": "Histogram gradient boosting", "tree": "Decision tree",
         "linear": "Linear regression", "logistic": "Logistic regression",
         "ridge": "Ridge", "baseline": "Constant baseline", "adaboost": "AdaBoost"}
sections = ["Session forecast", "Batch CSV", "Compare models", "Station profiles",
            "Explore data", "Drift"]
sample = (ROOT / "examples/sessions.csv").read_bytes()
example = next(csv.DictReader(io.StringIO(sample.decode("utf-8-sig"))))


def model_selector(task, title):
    winner = info["winners"][task]
    choices = [m for t, m in api.models if t == task]
    return st.selectbox(title, choices, index=choices.index(winner),
                        format_func=lambda m: names[m] + (" ★" if m == winner else ""))


def forecast(options):
    entry, result = st.columns([1.3, 1], gap="large")
    with entry:
        st.subheader("At plug-in")
        a, b = st.columns(2)
        station = a.selectbox("Station", list(info["stations"]))
        coords = info["stations"][station]
        row = {"station": station}
        row["port_type"] = b.selectbox("Power level", info["known"]["port_type"], index=1)
        day = a.date_input("California date", date(2019, 4, 8), min_value=date(2011,1,1),
                           max_value=date(2099,12,31))
        hour = b.time_input("Local time", time(9,15), step=60)
        row["start_local"] = f"{day} {hour:%H:%M}"
        for col, field in [(a, "port_number"), (b, "plug_type")]:
            row[field] = col.selectbox(field.replace("_", " ").capitalize(), info["known"][field])
        for col, field in [(a, "latitude"), (b, "longitude")]:
            row[field] = col.number_input(field.title(), value=float(coords[field]),
                                          format="%.6f", step=0.0001, key=station+field)
        with st.expander("Driver history (optional)"):
            st.caption("Only include sessions completed before arrival. Leave unknown values blank.")
            def set_history(fill):
                for key in HISTORY:
                    st.session_state[key] = example[key] if fill else ""
            a, b = st.columns(2)
            a.button("Use sample history", on_click=set_history, args=(True,))
            b.button("Clear history", on_click=set_history, args=(False,))
            labels = ["Prior sessions", "Mean energy (kWh)", "Long-stay share (0–1)",
                      "Mean minutes", "Last energy (kWh)", "Local driver (0 or 1)"]
            for i, (key, label) in enumerate(zip(HISTORY, labels)):
                row[key] = (a, b)[i % 2].text_input(label, key=key, placeholder=example[key])
    with result:
        st.subheader("Session outlook")
        st.caption("Updates automatically when you change an input.")
        response = api.batch({**options, "rows": [row]})
        out = response["results"][0]
        if "error" in out:
            st.error(out["error"])
            return
        with st.container(border=True):
            st.metric("Expected energy", f"{out['energy_kwh']:.2f} kWh")
            st.metric("Probability of staying over 2 hours", f"{out['probability']:.1%}")
            st.progress(out["probability"])
            st.write("**Predicted stay**", "Over 2 hours" if out["long_stay"] else "Up to 2 hours")
            if out["notes"]:
                st.caption(out["notes"])
        if "explanation" in response:
            st.markdown("**Top three factors**")
            st.caption("Contributions to logistic log-odds relative to the training mean.")
            for key, value in response["explanation"]["factors"].items():
                st.write(f"{key.replace('_',' ').capitalize()}  ·  {value:+.3f}")
        else:
            st.caption("Choose Logistic regression to see the three largest contributions.")
        st.info("Try the sample driver history at the default station and time. See how the forecast changes.")


def protect(value):
    """Escape spreadsheet formulas but keep numbers such as -122.16 intact (matches web/app.js)."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        try:
            if math.isfinite(float(value)):
                return value
        except ValueError:
            pass
        return "'" + value
    return value


def batch(options):
    st.subheader("Predict multiple sessions")
    st.caption("Use de-identified CSVs only. Up to 2,000 rows and 1 MB. Dates with slashes use US month/day order.")
    origin = st.radio("Input", ["Run sample", "Mixed example", "Upload CSV"], horizontal=True)
    if origin == "Upload CSV":
        upload = st.file_uploader("Choose a CSV", type=["csv"])
        st.download_button("Download template", sample, "sessions.csv", "text/csv")
        if upload is None:
            return
        if upload.size > 1_000_000:
            st.error("File exceeds 1 MB.")
            return
        data = upload.getvalue()
    else:
        data = sample if origin == "Run sample" else (ROOT / "examples/messy/mixed.csv").read_bytes()
        st.download_button("Download example", data, "example.csv", "text/csv")
    try:
        response = api.batch({**options, "csv": data})
    except (ValueError, csv.Error, OverflowError) as exc:
        st.error(str(exc))
        return
    st.write(f"**{response['passed']}** predictions · **{response['failed']}** invalid rows")
    cols = ["row", "energy_kwh", "probability", "long_stay", "notes", "error"]
    items = response["results"]
    st.dataframe(pd.DataFrame(items).reindex(columns=cols).fillna({"notes":"","error":""}),
                 hide_index=True, width="stretch")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow([protect(h) for h in response["headers"]] + ["prediction_" + k for k in cols])
    for cells, item in zip(response["cells"], items):
        writer.writerow([protect(v) for v in cells] + [protect(item.get(k,"")) for k in cols])
    st.download_button("Export results", buf.getvalue().encode("utf-8-sig"), "ev_predictions.csv",
                       "text/csv", type="primary")


def compare(options):
    a, b = st.columns([1.45, 1], gap="large")
    with a:
        year = st.radio("Evaluation year", [2019, 2020], horizontal=True)
        for task, title, cols in [
            ("energy", "Energy · lower MAE is better", ["mae","mse","rmse","r2"]),
            ("long_stay", "Long stays · higher AUC is better",
             ["accuracy","precision","recall","specificity","f1","auc"])]:
            st.markdown(f"**{title}**")
            scores = api.scores
            table = scores[(scores.task==task) & (scores.period==year)].set_index("model")[cols]
            table.index = [names[m] + (" ★" if m == info["winners"][task] else "") for m in table.index]
            st.dataframe(table.round(4), width="stretch")
        st.caption("Tables use the fixed validation cutoff of 50%.")
    with b:
        st.subheader("2019 confusion matrix")
        st.caption(f"{names[options['long_stay']]} at {options['threshold']:.0%}. Move the threshold above to explore the trade-off.")
        m = api.threshold(options)
        st.table(pd.DataFrame({"Predicted short":[m["tn"],m["fn"]],
                               "Predicted long":[m["fp"],m["tp"]]}, index=["Actual short","Actual long"]))
        x, y = st.columns(2)
        x.metric("Precision", f"{m['precision']:.1%}")
        y.metric("Recall", f"{m['recall']:.1%}")
        st.caption("The interactive matrix always uses 2019 labels. The saved model stays fixed.")


def profiles():
    st.subheader("Monthly usage patterns")
    method = st.selectbox("Clustering method", list(api.clusters),
                          format_func=lambda m: "K-Means++" if m=="k-means++" else "Hierarchical · "+m.title())
    table = pd.DataFrame(api.clusters[method])
    if method == "k-means++":
        table.insert(0, "group", [f"{i} · {label}" for i,label in enumerate(info["cluster_names"])])
    st.dataframe(table, width="stretch")
    st.caption("Shares range from 0 to 1. Morning covers 06:00–12:00, afternoon 12:00–18:00 and evening 18:00–24:00. Group numbers are specific to each method.")
    if method != "k-means++":
        st.info("Use K-Means++ to assign a new station-month. Hierarchical groups describe observed months only.")
        return
    st.markdown("**Assign a new station-month**")
    fields = st.columns(3)
    values = {}
    for i, (key, val) in enumerate(zip(api.columns, [120,0.2,0.5,0.3,0.15,0.98])):
        values[key] = fields[i%3].number_input(key.replace("_"," ").capitalize(),
                                              0.0 if i else 30, 1.0 if i else 1000000, val)
    try:
        idx = api.assign({"profile":values})["cluster"]
        st.success(f"Closest group {idx} · {info['cluster_names'][idx]}")
    except ValueError as exc:
        st.error(str(exc))


def explore():
    st.subheader("How do drivers use public chargers?")
    st.write("Palo Alto recorded 259,415 sessions across 33 fields. Cleaning retained 258,974 sessions at 46 stations.")
    labels = ["Quality checks", "Session volume", "Arrival hours", "Energy distribution",
              "Busiest stations", "Connection duration", "Energy by weekday",
              "Charging time and energy", "Station arrival patterns", "Driver history"]
    chart = st.selectbox("Chart", labels, index=2)
    st.image(api.figures[labels.index(chart)], caption=chart)


def drift():
    st.subheader("Change from 2019 to 2020")
    st.caption("Review any feature with a Population Stability Index (PSI) above 0.20. Performance can still change below this threshold.")
    x, y = st.columns(2)
    for col, task, metric, label, unit in [(x,"energy","mae","Energy MAE"," kWh"),(y,"long_stay","auc","Long-stay ROC-AUC","")]:
        scores = api.scores
        data = scores[(scores.task == task) & (scores.model == info["winners"][task])].set_index("period")[metric]
        col.metric(label, f"{data[2020]:.3f}{unit}", f"{data[2020]-data[2019]:+.3f} vs 2019",
                   delta_color="inverse" if metric=="mae" else "normal")
    st.dataframe(pd.DataFrame(info["drift"]).round(4), width="stretch", hide_index=True)


st.title("Palo Alto · EV charging")
st.caption("California, 2011–2020   /   Estimate energy at plug-in, identify long stays and compare station usage.")
page = st.radio("View", sections, horizontal=True, label_visibility="collapsed")
st.divider()
if page in sections[:3]:
    x,y,z = st.columns(3)
    with x:
        energy = model_selector("energy", "Energy model")
    with y:
        stay = model_selector("long_stay", "Long-stay model")
    cutoff = z.slider("Decision threshold (%)", 0, 100, 50)
    st.caption("★ Selected by time-based validation. The threshold only changes the long-stay decision.")
    [forecast, batch, compare][sections.index(page)]({"energy":energy,"long_stay":stay,"threshold":cutoff/100})
else:
    [profiles, explore, drift][sections.index(page)-3]()
st.divider()
st.caption("Historical estimates for education. Do not upload personal data. · [Project on GitHub](https://github.com/abobakrbayomi-cell/palo-alto-ev-analytics)")

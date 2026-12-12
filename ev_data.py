"""Palo Alto ChargePoint data access and deterministic session quality checks."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "ChargePoint Data CY20Q4.csv"
URL = "https://data.paloalto.gov/datasets/194693-electric-vehicle-charging-station-usage-july-2011-dec-2020.download/"
CHECKSUM = "e65f5f5d3861cdd6bf3da2de97aabe590d7708e001db1532202eec52081ba82c"
ZONE = "America/Los_Angeles"
CATEGORICAL = ["station", "port_type", "port_number", "plug_type", "weekday"]
PRIVATE = ["User ID", "Driver Postal Code", "Postal Code"]
HISTORY = ["driver_sessions", "driver_mean_kwh", "driver_long_rate",
           "driver_mean_minutes", "driver_last_kwh", "local_driver"]
NUMERIC = ["latitude", "longitude", "hour_sin", "hour_cos", "weekend"] + HISTORY
TARGETS = ["energy_kwh", "over_two_hours"]


def verify(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKSUM:
        raise ValueError("Unexpected CSV. Check the full CY20Q4 download against the README.")


def get_data():
    """Reuse a verified local file or download the complete archive atomically."""
    if RAW.exists():
        verify(RAW)
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(delete=False, dir=RAW.parent) as temp:
        partial = Path(temp.name)
    try:
        with urlopen(URL, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        verify(partial)
        partial.replace(RAW)
    finally:
        partial.unlink(missing_ok=True)
    return RAW


def local_time(values, zones):
    """Respect the source's explicit PST, PDT and UTC markers, including DST folds."""
    timestamps = pd.to_datetime(values, format="%m/%d/%Y %H:%M", errors="coerce")
    serial = pd.to_numeric(values, errors="coerce")
    excel = serial.between(40000, 45000)
    timestamps.loc[excel] = pd.to_datetime(
        serial[excel], unit="D", origin="1899-12-30"
    ).dt.round("s")
    offsets = zones.map({"PDT": 7, "PST": 8, "UTC": 0})
    if offsets.isna().any():
        raise ValueError("Unknown timezone marker in source data")
    utc = timestamps + pd.to_timedelta(offsets, unit="h")
    return utc.dt.tz_localize("UTC").dt.tz_convert(ZONE)


def prepare(raw):
    """Clean the fixed source. Leave category imputation and scaling for each CV fold."""
    unique = raw.drop_duplicates()
    start = local_time(unique["Start Date"], unique["Start Time Zone"])
    end = local_time(unique["End Date"], unique["End Time Zone"])
    total = pd.to_timedelta(unique["Total Duration (hh:mm:ss)"], errors="coerce")
    charging = pd.to_timedelta(unique["Charging Time (hh:mm:ss)"], errors="coerce")
    energy = pd.to_numeric(unique["Energy (kWh)"], errors="coerce")
    zero = pd.Timedelta(0)
    # Clock fields have minute resolution. Allow 60 seconds of rounding error.
    flags = pd.DataFrame({
        "Missing or nonpositive energy": energy.isna() | (energy <= 0),
        "Missing or reversed clock times": start.isna() | end.isna() | (end < start),
        "Missing or invalid duration": total.isna() | charging.isna() | (total <= zero) | (charging < zero),
        "Charging exceeds connection": charging > total,
        "Clock and duration differ by over 60 s": ((end - start) - total).abs() > pd.Timedelta(seconds=60),
    })
    keep = ~flags.any(axis=1)
    station = (unique["Station Name"].str.strip().str.removeprefix("PALO ALTO CA / ")
               .str.replace(r"#\s+(\d+)$", r"#\1", regex=True))
    phase = (start.dt.hour * 60 + start.dt.minute) * (2 * np.pi / 1440)
    data = pd.DataFrame({
        "start": start, "end": end, "station": station,
        "port_type": unique["Port Type"], "port_number": unique["Port Number"],
        "plug_type": unique["Plug Type"], "latitude": pd.to_numeric(unique["Latitude"]),
        "longitude": pd.to_numeric(unique["Longitude"]), "weekday": start.dt.day_name(),
        "hour_sin": np.sin(phase), "hour_cos": np.cos(phase),
        "weekend": (start.dt.day_of_week >= 5).astype(int),
        "connected_min": total.dt.total_seconds() / 60,
        "charging_min": charging.dt.total_seconds() / 60,
        "energy_kwh": energy, "over_two_hours": (total > pd.Timedelta(hours=2)).astype(int),
    })
    clean = data.loc[keep].join(unique[PRIVATE]).sort_values("start", kind="stable").reset_index(drop=True)
    return driver_history(clean), flags


def driver_history(frame):
    """Strict as-of join against cumulative snapshots in completion order.

    Only one snapshot per eligible row is needed even for nested overlaps.
    The most recent eligible START defines the previous session.
    """
    df = frame.sort_values("start", kind="stable").reset_index(drop=True)
    ids = df["User ID"].astype("string").str.strip().replace("", pd.NA)
    def zip5(key):
        return df[key].astype("string").str.strip().str.extract(
            r"^(\d{5})(?:-\d{4}|\.0+)?$", expand=False)
    df["local_driver"] = zip5("Driver Postal Code").eq(zip5("Postal Code")).astype("Float64").astype(float)
    for key in HISTORY[:-1]:
        df[key] = np.nan
    cols = ["start", "end", "energy_kwh", "connected_min", "over_two_hours"]
    valid = df.loc[ids.notna(), cols].copy()
    if valid.empty:
        return df
    valid["account"] = ids.loc[valid.index]
    valid["row"] = valid.index
    events = valid.sort_values("end", kind="stable").copy()
    group = events.groupby("account", sort=False)
    events["driver_sessions"] = count = group.cumcount() + 1
    for key, outcome in zip(HISTORY[1:4], ["energy_kwh", "over_two_hours", "connected_min"]):
        events[key] = group[outcome].cumsum() / count
    events["driver_last_kwh"] = df.energy_kwh.to_numpy()[group.row.cummax().to_numpy()]
    matched = pd.merge_asof(valid[["start", "row", "account"]],
                            events[["end", "account"] + HISTORY[:-1]],
                            by="account", left_on="start", right_on="end",
                            direction="backward", allow_exact_matches=False)
    # Each matched end is the MAXIMUM end in its cumulative prefix.
    assert (matched.end.isna() | (matched.end < matched.start)).all()
    assert matched.end.isna().equals(matched.driver_sessions.isna())
    df.loc[matched.row, HISTORY[:-1]] = matched[HISTORY[:-1]].to_numpy(dtype=float)
    return df


def station_months(sessions):
    """Use only arrival patterns and port mix, with no supervised outcomes."""
    hour = sessions.start.dt.hour
    rows = sessions.assign(
        month=sessions.start.dt.strftime("%Y-%m"),
        morning=hour.between(6, 11), afternoon=hour.between(12, 17),
        evening=hour.between(18, 23), level_2=sessions.port_type.eq("Level 2"),
    )
    groups = rows.groupby(["station", "month"])
    profiles = groups.agg(
        sessions=("start", "size"), weekend_share=("weekend", "mean"),
        morning_share=("morning", "mean"), afternoon_share=("afternoon", "mean"),
        evening_share=("evening", "mean"), level_2_share=("level_2", "mean"),
    )
    return profiles.loc[profiles.sessions >= 30].dropna().copy()


def development_folds(sessions):
    """Expanding validation years. Both labels must be available by each cutoff."""
    for year in range(2014, 2019):
        cutoff = pd.Timestamp(year=year, month=1, day=1, tz=ZONE)
        limit = pd.Timestamp(year=year + 1, month=1, day=1, tz=ZONE)
        train = sessions.end < cutoff
        val = (sessions.start >= cutoff) & (sessions.end < limit)
        yield year, np.flatnonzero(train), np.flatnonzero(val)

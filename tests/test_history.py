import numpy as np
import pandas as pd
from ev_data import HISTORY, driver_history


def test_overlaps_ties_reordering_and_anonymous():
    start = pd.Timestamp("2018-01-01", tz="America/Los_Angeles")
    data = pd.DataFrame({
        "start": start + pd.to_timedelta([0, 1, 2, 3, 5, 6, 8, 9, 10], unit="h"),
        "end": start + pd.to_timedelta([1, 7, 5, 4, 6, 8, 9, 10, 11], unit="h"),
        "User ID": ["A"]*7 + [None, None],
        "Driver Postal Code": ["00001"]*6 + [None]*3,
        "Postal Code": ["00001"]*9, "energy_kwh": np.arange(1., 10.)
    })
    data["connected_min"] = (data.end-data.start).dt.total_seconds()/60
    data["over_two_hours"] = (data.connected_min > 120).astype(int)
    result = driver_history(data.iloc[::-1])
    for i, row in result.iterrows():
        past = data[(data["User ID"] == row["User ID"]) & (data.end < row.start)]
        if past.empty:
            assert row[HISTORY[:-1]].isna().all()
        else:
            np.testing.assert_allclose(row[HISTORY[:-1]].astype(float),
                [len(past), past.energy_kwh.mean(), past.over_two_hours.mean(),
                 past.connected_min.mean(), past.energy_kwh.iloc[-1]])
    assert result.local_driver.iloc[:6].eq(1).all()
    assert result.local_driver.iloc[6:].isna().all()

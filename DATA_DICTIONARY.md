# Field guide and data decisions

## Access

City of Palo Alto, *Electric Vehicle Charging Station Usage (July 2011 – Dec 2020)*, released through its public Open Data portal. The portal allows public viewing and download without an account. The city lists February 8, 2021 as the update date. Use the full CSV from the Information tab. The code downloads directly from the city's server. The repository distributes code and aggregated findings.

[Catalog record](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/) · [Access information](https://data.paloalto.gov/home)

- File size in bytes — 85,445,823
- SHA-256 — `e65f5f5d3861cdd6bf3da2de97aabe590d7708e001db1532202eec52081ba82c`
- Unit — one recorded charging session. A connection can continue after charging pauses or stops.

## Original fields

| Source field | Meaning and use |
| --- | --- |
| Station Name | Public station label. Normalize the Bryant spacing variant. |
| MAC Address | Hardware identifier. Exclude from the analysis table. |
| Org Name | Operating organization. Context only. |
| Start Date | Plug-in timestamp. Derive calendar predictors and split chronologically. |
| Start Time Zone | Offset marker to resolve local clock time. |
| End Date | Unplug timestamp. Check consistency and outcome availability at cutoffs. |
| End Time Zone | Offset marker for the end timestamp. |
| Transaction Date (Pacific Time) | Transaction timestamp. Unavailable at plug-in. |
| Total Duration (hh:mm:ss) | Time connected. Defines the classification label. |
| Charging Time (hh:mm:ss) | Time drawing energy. Used in retrospective analysis and checks. |
| Energy (kWh) | Total energy delivered. Regression label. |
| GHG Savings (kg) | Estimated emissions savings derived from consumption. Exclude to prevent leakage. |
| Gasoline Savings (gallons) | Fuel equivalent derived from consumption. Exclude to prevent leakage. |
| Port Type | Charging level. Categorical input, sometimes absent. |
| Port Number | Connector position on the station. Treat as a category. |
| Plug Type | Connector standard known at plug-in. |
| EVSE ID | Equipment identifier with large gaps. Exclude. |
| Address 1 | Station street address. Redundant with location features. |
| City | Station city. Constant. |
| State/Province | Station region. Constant. |
| Postal Code | Station ZIP. Covered by station coordinates. |
| Country | Station country. Constant. |
| Latitude | Station latitude in degrees. Numerical input. |
| Longitude | Station longitude in degrees. Numerical input. |
| Currency | Billing metadata. Exclude. |
| Fee | Final session cost. Unavailable at plug-in. |
| Ended By | Session termination reason. Known only at the end. |
| Plug In Event Id | Event identifier. Unsuitable as a globally unique key. |
| Driver Postal Code | Internal only for the five-digit match. Never exported. |
| User ID | Internal grouping key only. Never encoded, logged or exported. |
| County | Station county. Incomplete and redundant. |
| System S/N | Equipment serial number. Exclude. |
| Model Number | Equipment model with gaps. Exclude from the initial feature set. |

## Derived fields and assumptions

The supervised feature set contains five categorical inputs and eleven numerical inputs. The numerical inputs are latitude, longitude, sine and cosine of local clock time, and a weekend indicator, plus the six fields below. The categories are station, port level, port number, connector standard and day of week. The classification label equals one for a total connection **strictly longer than 120 minutes**. The study uses this threshold to define a long stay. A different operating policy could choose a different threshold.

Clock times can have minute precision. Treat a difference above 60 seconds between elapsed clock time and reported connection duration as conflicting evidence. Recover spreadsheet serial dates using the Excel 1900 date system. Durations and energy are stored for outcomes and exploratory analysis. When reading the cleaned CSV, parse timestamps with `utc=True` before converting to America/Los_Angeles. Read port numbers as strings.

Station-month profiles require at least 30 starts and complete aggregate features. Shares use local time, with morning covering 06:00–11:59, afternoon 12:00–17:59 and evening 18:00–23:59. Midnight through 05:59 is the remaining share. Level 2 share uses known port types. Counts reflect recorded use and can vary with equipment coverage and operating days. Include only the six numeric profile columns in clustering. Station and month are grouping keys.

This is an observational, historical sample from one city. It lacks vehicle battery state, planned departure, station uptime and queue observations. The development results may change across time and networks.
## Optional driver context at plug-in

The operator can compute these summaries from its own records. The demo never accepts account or postal identifiers as features. The three original key columns remain internal to preparation. All joins use California timestamps with explicit time zones. We sort eligible sessions by completion, compute cumulative sums and counts for each known account, then look up the last snapshot with **end strictly before start**. Its latest end is asserted to precede the current arrival. This also excludes concurrent sessions and exact time ties. Later test arrivals may use earlier completed sessions in the same year, simulating an updating history while the fitted model stays frozen.

| Field | Definition |
| --- | --- |
| driver_sessions | Count of earlier completed connections |
| driver_mean_kwh | Arithmetic mean of energy in those connections |
| driver_long_rate | Fraction of those connections exceeding 120 minutes |
| driver_mean_minutes | Mean total connected minutes |
| driver_last_kwh | Energy of the most recently started eligible connection |
| local_driver | Whether the account and station five-digit ZIPs match, when both are known |

The first five fields are missing for new or anonymous accounts. A valid ZIP comparison is independent of history. Unavailable values stay missing until the fold-fitted median imputer. The app accepts optional summaries supplied by the operator, without looking up individual drivers.

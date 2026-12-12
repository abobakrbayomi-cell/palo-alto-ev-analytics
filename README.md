# EV charging in Palo Alto

**Benha National University · Faculty of Computer Science · Advanced Machine Learning**  
Phase 1 progress submission

[Open the executed notebook](Phase_1.ipynb) · [Read the field guide](DATA_DICTIONARY.md) · [City data source](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/)

The project helps charging station operators estimate energy needs and anticipate long connections as drivers plug in. The same records support a monthly view of how people use different stations.

| Task | Question | Available information |
| --- | --- | --- |
| Regression | How many kWh will the session deliver? | Station, connector, coordinates, local day and time |
| Classification | Will the car remain connected for over two hours? | Same plug-in features, with a probability and class planned |
| Clustering | Which station-months share arrival patterns? | Monthly starts, timing, weekend share and port mix |

## Evidence in Phase 1

| Course milestone | Notebook location |
| --- | --- |
| Problem definition, objectives and users | Opening table |
| Documented source, access, field meanings and limitations | Section 1 and the field guide |
| Initial preprocessing and audit | Section 2, including raw values, timing checks and before/after counts |
| Feature design and leakage prevention | Section 3, including five expanding validation folds |
| Exploratory analysis | Sections 4–5, with 12 questions, 8 plot types and 7 decisions |
| Planned algorithms and experiments | Section 6, including E01–E09, evaluation metrics and proposed bonus challenges |

## What the audit found

The complete source has **259,415 rows and 33 fields**. Four exact duplicates and 437 distinct sessions with conflicting timing evidence were set aside. The resulting table has **258,974 sessions** across 46 normalized station names. The audit recovers 40 spreadsheet-formatted end timestamps and preserves nine missing port types for later imputation experiments.

| Period | Records | Purpose |
| --- | ---: | --- |
| July 2011 through December 2018 | 191,198 | Exploration and five expanding validation folds |
| 2019 | 47,693 | Reserved for final model evaluation |
| 2020 | 20,075 | Separate assessment of temporal shift |
| Crossing cutoffs | 8 | Excluded from these partitions |

In development, 53.8% of connections lasted more than two hours. The weekday rate was 57.9%, compared with 40.6% on weekends. The median session delivered 6.85 kWh. A blanket upper IQR filter would discard 2.70% of sessions accounting for 11.16% of energy.

## Reproduce the notebook

Run the following in the project directory using Python 3.14 on Windows. Open the notebook in VS Code with the Jupyter extension and select the virtual environment, or use the terminal commands below. The first run needs internet access for packages and the source CSV. Keep the notebook alongside `ev_data.py`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -c "import nbformat, nbclient; book = nbformat.read('Phase_1.ipynb', as_version=4); nbclient.NotebookClient(book, timeout=300, kernel_name='python3').execute(); nbformat.write(book, 'Phase_1.ipynb')"
```

The downloader checks the complete CSV with SHA-256. For offline analysis, place the full [ChargePoint Data CY20Q4.csv](https://data.paloalto.gov/datasets/194693-electric-vehicle-charging-station-usage-july-2011-dec-2020.download/) under `data/raw/` before running. The city portal's export option limits the table to 10,000 rows.

| Local output in data/processed | Content |
| --- | --- |
| clean_sessions.csv | 16 fields including timestamps and both targets. Use the explicit predictor list in the notebook. |
| development_station_months.csv | 1,244 eligible station-months for clustering |
| raw_field_audit.csv | Missing counts and field cardinality |

## Next milestone

Phase 2 covers supervised and unsupervised model training, statistical comparisons, interactive application, input validation, model persistence, report and demonstration video. The experiments in section 6 are a plan. Current results describe the data.

The dataset belongs to the City of Palo Alto. Full session files and identifying fields are kept out of version control. All source identifiers in notebook output are column names or public station labels.

# EV charging in Palo Alto

**Benha National University · Faculty of Computer Science · Advanced Machine Learning**  
Session energy, long connections and monthly station profiles

[Exploration](Phase_1.ipynb) · [Experiments](Phase_2.ipynb) · [Technical report](Technical_Report.pdf) · [Video walkthrough](Demo.mp4) · [Field guide](DATA_DICTIONARY.md) · [City data](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/)

The project helps charging station operators estimate energy needs and anticipate long connections as drivers plug in. The same records support a monthly view of how people use different stations.

| Task | Question | Available information |
| --- | --- | --- |
| Regression | How many kWh will the session deliver? | Station, connector, coordinates, local day and time |
| Classification | Will the car remain connected for over two hours? | Same plug-in features, with a probability and class |
| Clustering | Which station-months share arrival patterns? | Monthly starts, timing, weekend share and port mix |

## Start the application

Open PowerShell in the extracted project folder. Use 64-bit Python 3.14. The saved pipelines, charts and test predictions run locally without downloading the source CSV or retraining. Install packages once before an offline demonstration. Load joblib artifacts only from a trusted checkout.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

Open [the dashboard](http://127.0.0.1:8000/) in a browser. Leave the terminal open. In another terminal in the same directory, run ` .\.venv\Scripts\python check_api.py` to verify the service. If the port is occupied, run `app.py --port 18372` and `check_api.py 18372` with the same interpreter. Ctrl+C stops the service.

1. **Session forecast** opens with the first synthetic example. The saved tree gives 10.30 kWh and logistic regression estimates a 68.0% chance of staying over two hours. Edit inputs and press Estimate session.
2. **Batch CSV** accepts [sessions.csv](examples/sessions.csv) and [mixed.csv](examples/mixed.csv). The latter reorders the headers, includes an unfamiliar location and tests bad coordinates and dates. Check row numbers before joining the exported results to the source.
3. **Compare models** shows 2019 test and 2020 shift metrics at 50%. Move the slider to update the separate 2019 precision, recall and confusion matrix. Stars indicate validation winners. A constant prior predicts every connection as long at 50% and has zero specificity.
4. **Station profiles** compares group averages from four methods. Use K-means++ to assign a new station-month. The prefilled profile belongs to group 2. Shares use fractions between zero and one.
5. **Explore data** shows cleaning and development charts from Phase 1.

## Results and limitations

| Validation choice | 2019 test | 2020 check |
| --- | --- | --- |
| Decision tree, depth 5 | MAE 5.172 kWh, R² 0.039 | MAE 5.993 kWh |
| Logistic regression | F1 0.629, ROC-AUC 0.670 | F1 0.629, ROC-AUC 0.682 |
| K-means++, 8 groups | Development silhouette 0.253 | No supervised test label |

2019 histogram boosting achieved MAE 5.084 kWh and ROC-AUC 0.702. The defaults stay tied to earlier validation. The energy tree barely improves on a median prediction (5.223 kWh MAE). Predictions are approximate, especially for very high energy, unobserved stations and dates outside the study. There is no battery state, intended departure or direct queue information. See [all scores](results/scores.csv) and [tuning results](results/search.csv).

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

## Reproduce the notebooks and training

Both notebooks contain executed outputs. To rebuild, use the environment above. Open them in VS Code with the Jupyter extension and select that environment, or run the following commands from the project root. The first run needs the city CSV. Stop the application before overwriting models, then restart it. In Phase 2 the optional RUN_TRAINING flag defaults to False because the middle command already trains the models.

```powershell
.\.venv\Scripts\python -c "import nbformat, nbclient; book = nbformat.read('Phase_1.ipynb', as_version=4); nbclient.NotebookClient(book, timeout=300, kernel_name='python3').execute(); nbformat.write(book, 'Phase_1.ipynb')"
.\.venv\Scripts\python train.py
.\.venv\Scripts\python -c "import nbformat, nbclient; book = nbformat.read('Phase_2.ipynb', as_version=4); nbclient.NotebookClient(book, timeout=600, kernel_name='python3').execute(); nbformat.write(book, 'Phase_2.ipynb')"
```

The downloader checks the complete CSV with SHA-256. For offline analysis, place the full [ChargePoint Data CY20Q4.csv](https://data.paloalto.gov/datasets/194693-electric-vehicle-charging-station-usage-july-2011-dec-2020.download/) under `data/raw/` before running. The city portal's export option limits the table to 10,000 rows.

| Local output in data/processed | Content |
| --- | --- |
| clean_sessions.csv | 16 fields including timestamps and both targets. Use the explicit predictor list in the notebook. |
| development_station_months.csv | 1,244 eligible station-months for clustering |
| raw_field_audit.csv | Missing counts and field cardinality |

## Where to find the experiments

* `ev_data.py` verifies the source, cleans sessions, defines time folds and builds station-month profiles. `models.py` defines the input contract and fitted transformations.
* `train.py` runs E01–E07. The common search sample contains 15,000 complete port rows plus all nine missing port types. Five expanding validation years span 2014–2018. GridSearchCV chooses by minimum MAE or maximum binary F1 among input-dependent candidates at 50%. The constant references remain visible. Seed 47 controls sampling and stochastic fits. Each configuration selected for its family is refitted on the entire development set.
* `profiles.py` runs E08–E09 with six standardized monthly variables, k from 2 to 8 and five matched seeds. The algorithm uses ten starts for the final K-means fit. Ward, average and complete labels apply to observed rows only.
* `results/` contains fitted pipelines, selected keys, aggregate profiles, experiment tables, timings and anonymous 2019 label and prediction arrays. The XAI section of Phase 2 uses the source CSV to reconstruct individual and global logistic effects. Other bonus evidence covers saved automatic selection, the dynamic threshold and the HTTP checks.

## Local JSON API

Send POST requests as JSON to the same host. Use a maximum of 2,000 records and 1 MB per request. For example, run this in PowerShell while the service is running on its default port.

```powershell
$body = @{ csv = Get-Content -Raw examples/sessions.csv; threshold = 0.50 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType application/json -Body $body | ConvertTo-Json -Depth 5
```

| Route | Input | Output |
| --- | --- | --- |
| GET /api/overview | None | Validation winners, scores, station defaults, profile fields and groups |
| POST /api/predict | Either csv text or a rows array of objects using the sample headers | Models, threshold and results with row, energy_kwh, probability, long_stay and notes or error |
| POST /api/threshold | Optional long_stay model and threshold from 0 to 1 | tn, fp, fn, tp, precision and recall for 2019 |
| POST /api/cluster | profile object with sessions, weekend_share, morning_share, afternoon_share, evening_share and level_2_share | Integer cluster index |

For prediction, optional model keys are `energy` and `long_stay`. Both accept baseline, tree, adaboost and histgb. Energy also accepts linear and long_stay accepts logistic. Use a local California start_local value such as 2019-04-08 09:15. Supply port_number as a string. Blank coordinates use training medians, missing categories use a special level and unknown values generate warnings. Unusable requests return HTTP 400 with an error message. A mixed batch returns HTTP 200 with errors beside the affected rows. See [recorded checks](results/api_check.txt).

The application binds to the loopback interface. Raw city records, account identifiers and student details are excluded from the public release. Fill the report’s team fields in a private copy before submission.

# EV charging in Palo Alto

**[Open the live Streamlit demo](https://palo-alto-ev-charging.streamlit.app/)** · [Watch the silent walkthrough](Demo.mp4) · [Read the technical report](Technical_Report.pdf)

Benha National University · Faculty of Computer Science · Advanced Machine Learning

At plug-in, a station operator can estimate how much energy a vehicle will draw and how likely it is to stay connected for more than two hours. A separate analysis groups stations by monthly usage patterns. The models use historical data from Palo Alto, California, collected from July 2011 through December 2020.

[Phase 1 · Data and exploration](Phase_1.ipynb) · [Phase 2 · Models and evaluation](Phase_2.ipynb) · [Data dictionary](DATA_DICTIONARY.md) · [Team plan](CONTRIBUTING_TEAM.md)

## Try the live demo

Open [palo-alto-ev-charging.streamlit.app](https://palo-alto-ev-charging.streamlit.app/) in a browser. The demo includes fitted models and synthetic examples, so you can try it without installing Python or uploading data.

1. In **Session forecast**, keep the starred models and the default session at `BRYANT #1` on April 8, 2019 at 09:15 California time.
2. Expand **Driver history (optional)** and click **Use sample history**. The forecast updates automatically. Select **Clear history** to return to the first result.

| Same session, different driver context | Predicted energy | Probability of staying over 2 hours |
|---|---:|---:|
| Blank history, using training medians | 8.02 kWh | 64.2% |
| Sample history, 18 completed sessions | 13.17 kWh | 83.6% |

Both probabilities exceed the default 50% decision threshold. The sample illustrates how the estimate changes when prior sessions are available. The probabilities apply to this session alone.

### What to explore

| View | Try this |
|---|---|
| **Session forecast** | Switch energy to **Ridge** and long stays to **Logistic regression** to see the three largest signed contributions to the classification score in log-odds. |
| **Batch CSV** | Select **Run sample** or **Mixed example**, then **Export results**. The [mixed example](examples/messy/mixed.csv) produces two predictions, one with warnings, and three row errors. |
| **Compare models** | Compare 2019 with 2020. Move the decision threshold to see the 2019 confusion matrix, precision and recall change. The tables retain the saved 50% cutoff. |
| **Station profiles** | Compare K-Means++ with Ward, average and complete linkage. Choose K-Means++ to assign a new station-month with at least 30 starts. |
| **Explore data** | Inspect ten charts covering data quality, arrival patterns, energy use and driver history. |
| **Drift** | Compare model performance and input distributions across years. A Population Stability Index (PSI) above 0.20 triggers a review. |

For custom batches, start from [sessions.csv](examples/sessions.csv) or test the [29 input fixtures](examples/messy/). Upload only de-identified files, up to 2,000 rows and 1 MB. See [CSV format and privacy](#csv-format-and-privacy) for the required fields.

## Run locally

Both interfaces use the same [prediction code](app.py), [preprocessing](models.py) and [saved models and results](results/). The original dashboard and JSON API run from `main`. Streamlit Community Cloud uses the [streamlit-demo branch](https://github.com/abobakrbayomi-cell/palo-alto-ev-analytics/tree/streamlit-demo) and [streamlit_app.py](https://github.com/abobakrbayomi-cell/palo-alto-ev-analytics/blob/streamlit-demo/streamlit_app.py) with Python 3.14.

The commands below use PowerShell and 64-bit Python 3.14. Run each example from the directory where you want to clone the project. If you already have the corresponding branch, start at the virtual environment step in its project root. Only load joblib files from a trusted checkout.

### Original dashboard and local API

```powershell
git clone --branch main https://github.com/abobakrbayomi-cell/palo-alto-ev-analytics.git
Set-Location palo-alto-ev-analytics
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

Open [the local dashboard](http://127.0.0.1:8000/). The dashboard runs offline after installation. To reproduce the sample forecast, enter `18`, `12.5`, `0.78`, `168`, `14`, `1` in the optional history fields in order, then click **Estimate session**.

In a second PowerShell window, run these checks from the same project root. The test suite starts an isolated service. The API check uses the running dashboard.

```powershell
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python check_api.py
```

If port 8000 is occupied, pass `--port 8001` to `app.py` and `8001` to `check_api.py`. Press Ctrl+C to stop the server.

### Streamlit interface

```powershell
git clone --branch streamlit-demo --single-branch https://github.com/abobakrbayomi-cell/palo-alto-ev-analytics.git palo-alto-ev-streamlit
Set-Location palo-alto-ev-streamlit
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit, normally [http://localhost:8501](http://localhost:8501/). Streamlit calls the prediction code directly. You can leave the local API server stopped.

## Evidence and results

The [city catalog](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/) covers July 2011 through December 2020. Of 259,415 rows and 33 original fields, four duplicates and 437 distinct timing conflicts were excluded. The 258,974 cleaned sessions include 191,198 development sessions, 47,693 sessions in the 2019 historical benchmark and 20,075 sessions in the 2020 shift check. Eight crossing sessions are excluded from supervised partitions.

The search uses 40,000 sampled development rows plus nine port gaps, seed 47 and five expanding validation years from 2014 to 2018. Training ends before each validation year. Pipeline and ColumnTransformer fit learned steps within each fold. Every model family is refitted on all development rows. Selection minimizes validation MAE or maximizes ROC-AUC. The chosen threshold maximizes pooled validation macro-F1.

**Histogram gradient boosting** (`histgb`) won both validation comparisons. The saved cutoff is 50%. Earlier reviews examined the 2019 labels, so we treat 2019 as a historical benchmark. Model selection and threshold tuning used development data only.

| Selected model metric | 2019 | 2020 |
|---|---:|---:|
| Energy MAE, lower is better | 3.6581 kWh | 4.1627 kWh |
| Long-stay ROC-AUC, higher is better | 0.8149 | 0.8425 |
| Long-stay accuracy at 50% | 73.69% | 76.59% |

K-Means++ grouped 1,244 eligible station-months into eight usage profiles. The silhouette score of 0.253 indicates overlap between groups. See the [clustering comparison](results/clustering.csv) and [station-month profiles](results/profiles.csv).

<details>
<summary>Full model comparisons for 2019 and 2020</summary>

Cross-validation scores repeat for each evaluation year. See [scores.csv](results/scores.csv) for training time, prediction time and model size.

| Energy model | Year | CV MAE | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|---|
| baseline | 2019 | 4.5264 | 5.2225 | 66.8673 | 8.1772 | -0.0877 |
| baseline | 2020 | 4.5264 | 6.0978 | 91.5351 | 9.5674 | -0.1076 |
| tree | 2019 | 3.4153 | 3.7598 | 36.3887 | 6.0323 | 0.4081 |
| tree | 2020 | 3.4153 | 4.2740 | 47.7548 | 6.9105 | 0.4222 |
| adaboost | 2019 | 3.5506 | 4.0619 | 37.9153 | 6.1575 | 0.3832 |
| adaboost | 2020 | 3.5506 | 4.5279 | 48.0924 | 6.9349 | 0.4181 |
| histgb | 2019 | 3.3185 | 3.6581 | 34.5722 | 5.8798 | 0.4376 |
| histgb | 2020 | 3.3185 | 4.1627 | 45.4804 | 6.7439 | 0.4497 |
| linear | 2019 | 3.4014 | 3.7577 | 36.3545 | 6.0295 | 0.4086 |
| linear | 2020 | 3.4014 | 4.1984 | 45.8285 | 6.7697 | 0.4455 |
| ridge | 2019 | 3.3827 | 3.7566 | 36.3493 | 6.0290 | 0.4087 |
| ridge | 2020 | 3.3827 | 4.1985 | 45.8269 | 6.7696 | 0.4455 |

| Long-stay model | Year | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| baseline | 2019 | 0.5000 | 0.4848 | 0.4848 | 1.0000 | 0.0000 | 0.6530 | 0.5000 |
| baseline | 2020 | 0.5000 | 0.4655 | 0.4655 | 1.0000 | 0.0000 | 0.6352 | 0.5000 |
| tree | 2019 | 0.7846 | 0.7302 | 0.7471 | 0.6704 | 0.7864 | 0.7067 | 0.8010 |
| tree | 2020 | 0.7846 | 0.7543 | 0.7483 | 0.7113 | 0.7917 | 0.7293 | 0.8251 |
| adaboost | 2019 | 0.7913 | 0.7297 | 0.7390 | 0.6840 | 0.7726 | 0.7104 | 0.8037 |
| adaboost | 2020 | 0.7913 | 0.7569 | 0.7433 | 0.7297 | 0.7806 | 0.7364 | 0.8314 |
| histgb | 2019 | 0.8020 | 0.7369 | 0.7467 | 0.6920 | 0.7791 | 0.7183 | 0.8149 |
| histgb | 2020 | 0.8020 | 0.7659 | 0.7556 | 0.7347 | 0.7931 | 0.7450 | 0.8425 |
| logistic | 2019 | 0.7858 | 0.7174 | 0.6964 | 0.7396 | 0.6966 | 0.7173 | 0.7979 |
| logistic | 2020 | 0.7858 | 0.7522 | 0.7163 | 0.7745 | 0.7328 | 0.7442 | 0.8330 |

</details>

### Interpretation and limitations

Ridge and logistic regression both use the pinned scikit-learn 1.10.0 parameter `model__alpha`. Both selected 100 from 0.01, 0.1, 1, 10, 100 and 1000. An endpoint would trigger one additional power of ten.

The [Ridge diagnostic](results/ridge_coordinates.csv) compares the previous and revised numeric blocks on the same folds. The revised pipeline drops station coordinates and the redundant weekend flag. With alpha fixed at one for E01–E05, the three scaling choices differ by less than 0.003 kWh MAE. Seven principal components preserve over 97% of numeric variance across the folds. PCA slightly increases error. See the [controlled experiments](results/preprocessing.csv).

The constant prior flags every session at the chosen cutoff. Its zero specificity motivates comparing ranking quality and both error types. Missing driver history matters. On the 2018 validation stress test, completely masking account context increased MAE and lowered AUC. Freezing the models still allows updates to an account’s observed history after each completed connection. Battery state, intended departure, equipment downtime, queues and other cities remain outside scope.

## CSV format and privacy

Required headers are `start_local,station,port_type,port_number,plug_type,latitude,longitude`. The six optional fields are `driver_sessions,driver_mean_kwh,driver_long_rate,driver_mean_minutes,driver_last_kwh,local_driver`. Counts are whole, energy values are at most 200 kWh and shares are between zero and one. All history values must be finite and non-negative. Blank optional inputs are imputed. Earlier sessions qualify only when their end strictly precedes the new start. Postal match can be supplied even for a first visit. Never upload raw account IDs, driver ZIPs or other personal fields.

Use UTF-8, UTF-8 BOM or Windows-1252 with comma, tab or semicolon delimiters. Headers ignore case, whitespace and dashes. US month/day/year and year-first slash dates are accepted. ISO dates may include time and seconds. Year-last dates with dashes accept both orders. Dates such as 08/04/2019 are read as month/day (US). Ambiguous readings are flagged. Empty trailing fields are ignored. A non-empty extra field produces a row error. A date alone implies midnight with a note. Unfamiliar locations and dates outside the study window trigger warnings.

## Reproduce the notebooks and training

Both notebooks contain executed outputs. To rebuild, use the `main` environment from [Original dashboard and local API](#original-dashboard-and-local-api). Open them in VS Code with the Jupyter extension and select that environment, or run the following commands from the project root. The preparation step downloads the city CSV on the first run. The live demo and local forecasts use the saved pipelines and do not need the raw dataset. Stop the application before overwriting models, then restart it. In Phase 2 the optional RUN_TRAINING flag defaults to False because the middle command already trains the models.

```powershell
.\.venv\Scripts\python -c "import nbformat, nbclient; book = nbformat.read('Phase_1.ipynb', as_version=4); nbclient.NotebookClient(book, timeout=300, kernel_name='python3').execute(); nbformat.write(book, 'Phase_1.ipynb')"
.\.venv\Scripts\python train.py
.\.venv\Scripts\python -c "import nbformat, nbclient; book = nbformat.read('Phase_2.ipynb', as_version=4); nbclient.NotebookClient(book, timeout=600, kernel_name='python3').execute(); nbformat.write(book, 'Phase_2.ipynb')"
```

The downloader checks the complete CSV with SHA-256. For offline analysis, place the full [ChargePoint Data CY20Q4.csv](https://data.paloalto.gov/datasets/194693-electric-vehicle-charging-station-usage-july-2011-dec-2020.download/) under `data/raw/` before running. The city portal's export option limits the table to 10,000 rows.

| Local output in data/processed | Content |
| --- | --- |
| clean_sessions.csv | 22 fields including timestamps and both targets. Use the explicit predictor list in the notebook. |
| development_station_months.csv | 1,244 eligible station-months for clustering |
| raw_field_audit.csv | Missing counts and field cardinality |

## Experiment map

- [ev_data.py](ev_data.py) computes cumulative histories by completion time. A strict backward join excludes ties and overlapping sessions. [models.py](models.py) defines the shared transformations. [tests/test_history.py](tests/test_history.py) checks the result against direct filtering.
- [train.py](train.py) runs E01–E07 with Ridge ablations, stabilized linear regression, logistic regression, trees, AdaBoost and histogram gradient boosting. [Search](results/search.csv), [scores](results/scores.csv), [validation predictions](results/threshold_cv.csv) and [threshold curve](results/threshold_curve.csv) document the decisions. Times vary between runs.
- [profiles.py](profiles.py) covers E08–E09 on six standardized, label-free monthly features with k from 2 to 12, five matched starting seeds and three linkages.
- **Explainable AI** combines exact logistic effects with permutation and partial dependence on 2018 validation records. **Drift monitoring** uses [monitoring.py](monitoring.py) with a PSI alert above 0.20. **Robustness testing** combines [pytest](tests/test_inputs.py) with a [five-level masking study](results/robustness.csv) generated by Phase 2. Model selection and threshold discussion are core requirements.

## Local JSON API

Send POST requests as JSON to the same host. Use a maximum of 2,000 records and 1 MB per file (1.4 MB JSON body). For example, run this in PowerShell while the service is running on its default port.

```powershell
$body = @{ csv = Get-Content -Raw examples/sessions.csv; threshold = 0.50 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType application/json -Body $body | ConvertTo-Json -Depth 5
```

| Route | Input | Output |
| --- | --- | --- |
| GET /api/overview | None | Validation winners, scores, station defaults, profile fields and groups |
| POST /api/predict | Either csv text, csv_base64 file bytes or a rows array of objects using the sample headers | Models, threshold and results with row, energy_kwh, probability, long_stay and notes or error |
| POST /api/threshold | Optional long_stay model and threshold from 0 to 1 | tn, fp, fn, tp, precision and recall for 2019 |
| POST /api/cluster | profile object with sessions, weekend_share, morning_share, afternoon_share, evening_share and level_2_share | Integer cluster index |

For prediction, optional model keys are `energy` and `long_stay`. Both accept baseline, tree, adaboost and histgb. Energy also accepts linear or ridge and long_stay accepts logistic. Use a local California start_local value such as 2019-04-08 09:15. Supply port_number as a string. Blank coordinates use training medians, missing categories use a special level and unknown values generate warnings. Unusable requests return HTTP 400 with an error message. Files with valid headers return HTTP 200 even when every row fails. Each response contains total, passed, failed and individual row results. CSV responses include headers and cells. A single logistic prediction also returns a centered reference logit, top three signed terms and the sum of remaining contributions. See [recorded checks](results/api_check.txt).

The local server binds to the loopback interface. The public Streamlit demo provides the interactive views. Run `app.py` locally to use the JSON endpoints above.

For a single prediction with history use the same running server.

```powershell
$record = Import-Csv examples/sessions.csv | Select-Object -First 1
$body = @{ rows = @($record); long_stay = 'logistic' } | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType application/json -Body $body | ConvertTo-Json -Depth 6
```

## Submission files

The public repository includes the executed notebooks, source code, fitted pipelines, tests, examples, [technical report](Technical_Report.pdf) and [silent demonstration video](Demo.mp4). The [live Streamlit demo](https://palo-alto-ev-charging.streamlit.app/) lets reviewers try the workflow directly.

Keep student details and individual contributions in the private submission copy of the report. Before sharing the team archive, verify the names, sections, IDs and roles, leave grades blank and check that the video plays after extraction. Exclude raw city data, driver identifiers and local environments.

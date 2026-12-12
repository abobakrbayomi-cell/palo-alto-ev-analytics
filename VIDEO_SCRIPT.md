# Narrated screen recording · 4 minutes 20 seconds

## Recording checklist

- [ ] Set the screen to 1920 × 1080 and check that the dashboard and notebook text are legible.
- [ ] Start the app with `python app.py` and open the printed local address.
- [ ] Close personal tabs, hide notifications and use synthetic inputs only.
- [ ] Keep `examples/messy/mixed.csv` ready for the upload.
- [ ] Aim for 4–5 minutes with the team’s own narration.
- [ ] Export the recording as an MP4 named `Demo.mp4`.
- [ ] Add `Demo.mp4` to the repository root and to the final ZIP.

Record the live app with the speaker’s own voice. Use only synthetic examples. Open both executed notebooks and keep the output of python -m pytest ready. Read the numbers live if a later training run changes them.

## 0:00–0:25 · Operator problem

**Show** Explore data and Arrival hours.

**Say** “When a vehicle connects in Palo Alto, an operator wants to estimate energy demand and whether the connector will be occupied for more than two hours. We also compare monthly patterns across stations. These records cover July 2011 through December 2020. The busiest arrival hour starts at eleven in the morning.”

## 0:25–1:05 · One forecast

**Show** Session forecast with the original station, local date and blank history. Expand Driver history. Enter 18, 12.5, 0.78, 168, 14 and 1 in order. Click Estimate session.

**Say** “First we see the estimate for a driver with no supplied history. Those blanks use medians learned during training. Now I’m entering a synthetic repeat driver’s earlier sessions. We use only sessions that ended strictly before arrival. Even a session ending at this exact moment is excluded. The selected models predict about 13.17 kilowatt-hours and an 83.6 percent chance of a long connection. We never enter a real account number.”

## 1:05–1:35 · Switching models and explaining a decision

**Show** Switch energy to Ridge, point to the updated error note, then switch the classifier to Logistic regression. Point to Top 3 factors. Restore both starred models.

**Say** “The forecast card reports the selected model’s error on 2019. For logistic regression we can explain the score exactly. Each factor shows a signed contribution relative to the training mean. A positive term raises log-odds. These are model effects and do not prove causality.”

## 1:35–2:05 · Threshold trade-off

**Show** Compare models. Move from 50% to 65% and back.

**Say** “We selected histogram boosting by validation MAE and ROC-AUC, then chose the cutoff using macro-F1 on earlier out-of-fold predictions. This screen explores 2019 after those choices were locked. Raising the cutoff reduces false alarms but misses more long sessions. The constant rule illustrates why we also need specificity.”

## 2:05–2:40 · Messy input and export

**Show** Batch CSV. Choose examples/messy/mixed.csv, highlight the warnings and row errors, export and open the downloaded CSV. Scroll across to the error column.

**Say** “Two rows passed and three failed. An unfamiliar station still gets a prediction with a warning. Invalid coordinates, a bad date and an out-of-range long-stay fraction receive individual errors. The export retains the original fields alongside the predictions. Even an entirely invalid batch keeps all row errors.”

## 2:40–3:00 · Station groups

**Show** Station profiles and Assign month. Switch to Ward.

**Say** “Our example month has 120 starts. K-means puts it in group two, with steady morning activity. Hierarchical groups summarize the observed sample. Silhouette near a quarter suggests weak separation, so use the labels for comparison.”

## 3:00–3:40 · Notebook tour and explainability

**Show** Phase 1 Q13. In Phase 2 show the depth and boosting curves, then the permutation and partial-dependence plots.

**Say** “We checked the connection between earlier energy and the next session. Our search uses five expanding years and the same sampled records. These curves show where deeper trees or extra boosting rounds stop helping. Shuffling earlier mean energy affects energy estimates most. Shuffling the earlier long-stay rate has the biggest effect on classifier ranking. The partial-dependence curves show how average predictions respond.”

## 3:40–4:20 · Drift and robustness

**Show** Drift, then Phase 2 section 9 and the pytest result.

**Say** “We review population stability above 0.20. No feature crossed that level. Energy error still increased in 2020, while classifier AUC improved. We also masked history at five severity levels on 2018 validation sessions. Removing it entirely raised energy error from about 3.36 to 4.47 kilowatt-hours. Our automated tests cover unexpected file formats, missing values, overlapping sessions and invalid inputs. The application loads saved classical models locally. Current battery state and planned departure remain unknown.”

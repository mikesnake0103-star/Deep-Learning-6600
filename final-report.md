# Forecasting Los Angeles Highway Speeds with a Graph Neural Network

DSAN 6600 · Neural Nets & Advanced Deep Learning · Georgetown · Fall 2026 · Final report

**Team:** Mike and Jason

The report builds on three check-ins, which are kept unchanged as graded snapshots: [Check-in 1](Project_check_in_1/check-in-1.md) (problem, data, evaluation plan), [Check-in 2](Project_check_in_2/check-in-2.md) (GRU baseline and its failures) and [Check-in 3](Project_check_in_3/check-in-3.md) (Graph WaveNet and its ablation). How to run everything is in the [README](README.md).

Every number below comes from a saved result file or log. An HTML comment after each table or paragraph names the file (view the raw markdown to see them), and the [evidence index](#12-evidence-index) maps each main claim to its figure, table and source. The numbers introduced in this report (the final table and the three summary figures) are produced by [`notebooks/final_summary.ipynb`](notebooks/final_summary.ipynb) from the committed checkpoints.

**Contents:** [1 Problem](#1-problem-motivation-and-success-criteria) · [2 Data](#2-data-and-what-the-eda-changed) · [3 Evaluation](#3-evaluation-protocol) · [4 Models](#4-models) · [5 Results](#5-results) · [6 Ablation](#6-ablation-is-it-the-graph) · [7 Failure analysis](#7-failure-analysis-across-the-project) · [8 Limitations](#8-limitations) · [9 Reflection](#9-reflection) · [10 Next steps](#10-next-steps) · [11 Reproducibility](#11-reproducibility) · [12 Evidence index](#12-evidence-index) · [References](#references)

---

## Summary
We forecast traffic speed at 207 loop detectors on Los Angeles highways, 5 to 60 minutes ahead, from the previous hour of readings (METR-LA). A shared-weight GRU that reads one sensor at a time beat both non-neural baselines at short horizons but fell behind a historical-average lookup table at 60 minutes, and it reacted to sudden congestion only after the slowdown reached its own input. Graph WaveNet, which passes information along the road graph, lowered the test MAE from 2.99 / 3.60 / 4.46 to 2.70 / 3.07 / 3.48 mph at 15 / 30 / 60 minutes and improved every one of the 207 sensors at 60 minutes. The same network with its graph convolutions removed performed like the GRU, so about 97% of the gain comes from reading other sensors. The remaining large errors are unusual slowdowns that are not yet visible at the sensor itself or at its neighbours.
<!-- source: figures/final/results_table.csv; figures/final/ablation.csv; Project_check_in_3/figures/share_sensors_better.csv -->

## 1. Problem, motivation and success criteria
**Task.** Given the last 12 readings (one hour at 5-minute resolution) at all 207 sensors, predict the next 12 readings at every sensor. We report masked MAE, RMSE and MAPE at 15, 30 and 60 minutes, the convention in the literature.

**Why it is a good deep-learning problem.** Traffic speed combines strong daily and weekly periodicity with abrupt, non-recurrent breakdowns, and congestion propagates along the road network. A model that only sees one sensor's history can learn the periodic part. We wanted to know whether a model that also sees the road graph can anticipate breakdowns that start elsewhere, and how much of any gain is due to the graph itself and how much to a larger network.

**Success criteria**, fixed in [Check-in 1 §1](Project_check_in_1/check-in-1.md#1-problem-framing--scope) before any model was trained:

| Criterion (from CI1) | Outcome |
|---|---|
| Neural baseline beats both non-neural probes at every horizon (MAE below 3.71 / 4.19 / 4.19) | **Not met.** The GRU reached 2.99 / 3.60 but 4.46 at 60 min, worse than the historical average (4.19). |
| Graph model improves on the baseline at every horizon | **Met.** Graph WaveNet: 2.70 / 3.07 / 3.48. |
| Graph vs no-graph ablation shows the gain comes from the adjacency | **Met, with one qualification.** The graph accounts for 97% of the gain, but our ablation removes the road graph and the learned adjacency together (§6). |
| Error broken down by horizon, time of day, sensor and post-outage windows | **Met** (§7). |
<!-- source: Project_check_in_1/figures/probe_results.csv; figures/final/results_table.csv; figures/final/ablation.csv -->

## 2. Data and what the EDA changed
METR-LA (Li et al., 2018; raw data from LA Metro, Jagadish et al., 2014) has 34,272 timestamps × 207 sensors at 5-minute resolution, from 2012-03-01 to 2012-06-27, plus a 207 × 207 directed road-distance adjacency matrix. The data has no explicit license, so we do not redistribute it; [Project_check_in_1/data/README.md](Project_check_in_1/data/README.md) documents where to get it and our usage stance.

Five findings from the Check-in 1 audit shaped every model that followed:

| EDA finding | Evidence (CI1 §3) | Decision it drove |
|---|---|---|
| Missing readings are stored as **0.0**: 8.11% of entries, including 2,148 timestamps (6.27%) when every sensor reads 0. The test split has more zeros than train (12.1% vs 7.1%). | B, E | Masked loss and metrics, so zeros are never targets; inputs mean-filled after z-scoring plus a binary mask channel (a raw 0 would z-score to −4.57, a fake traffic jam). Post-outage windows analysed separately. |
| Speeds are **capped at 70.0 mph**; one sensor reads exactly 70 for 25.2% of its samples. | C | Free-flow error is artificially small; we report congested (< 40 mph) and free-flow error separately. |
| Two weekday rush-hour dips (network mean 48.8 mph at 08:20 and 44.4 mph at 17:25, against about 63.7 at night). | D | Time of day as a sin/cos input; error analysed by hour. |
| Autocorrelation falls from 0.86 at 5 min to 0.57 at 1 h. | F | Persistence is strong at short horizons; the room for learned models grows with the horizon. |
| **Neighbours share non-periodic dynamics:** after removing each sensor's weekly profile, the median residual correlation rises from 0.05 for unlinked pairs to 0.65 for strongly linked ones. | G | The central hypothesis: a graph model can use signal that a per-sensor model cannot. |
<!-- source: Project_check_in_1/check-in-1.md §3 (numbers from Project_check_in_1/notebooks/01_eda.ipynb) -->

## 3. Evaluation protocol
One protocol, fixed in Check-in 1 and applied unchanged to every model ([CI1 §4](Project_check_in_1/check-in-1.md#4-evaluation-plan)). The data modules were copied byte for byte from CI1 into CI2 and CI3, and every model was scored with the same evaluation code.

* **Split:** chronological 70 / 10 / 20 on timestamps, split first and windowed second, so no window crosses a boundary. Test: 6,832 windows from 2012-06-04 to 2012-06-27.
* **Normalization:** one global z-score from nonzero train values (mean 58.58, std 12.82 mph).
* **Metrics:** masked MAE, RMSE and MAPE in mph, excluding zero (missing) targets, which are 12.1% of test targets. Masked MAE is also the training loss.
* **Model selection:** validation masked MAE only. The test set was scored once per final model.
* **Comparability:** published papers cut windows before splitting, so their numbers are reference points, not exact comparisons (§5.5). Our historical-average baseline (4.19) is close to the 4.16 reported by Li et al. (2018), which suggests the pipelines agree.
<!-- source: Project_check_in_1/check-in-1.md §4; Project_check_in_1/figures/probe_results.csv -->

## 4. Models

| Model | What it sees | Parameters | Where |
|---|---|---|---|
| Persistence | the sensor's last observed value | 0 | `src/baselines.py` |
| Historical average (HA) | train mean per sensor × day of week × 5-min slot | lookup table | `src/baselines.py` |
| GRU (CI2) | one sensor's last hour, shared weights across sensors; 2 layers, hidden 64, direct 12-step head | 51,340 | [CI2 §2](Project_check_in_2/check-in-2.md#2-model-a-shared-weight-gru-with-a-direct-multi-horizon-head) |
| Graph WaveNet, full (CI3) | all sensors: gated dilated temporal convolutions + diffusion graph convolutions over the road graph (both directions) and a learned adaptive adjacency | 301,016 | [CI3 §3](Project_check_in_3/check-in-3.md#3-model-graph-wavenet) |
| Graph WaveNet, no-graph (CI3) | identical, but every graph convolution replaced by a 1 × 1 convolution, so no information moves between sensors | 247,724 | same |
<!-- source: Project_check_in_3/figures/cost.csv -->

All three neural models use the same four inputs (speed, missing mask, sin and cos of time of day), the same masked-MAE loss, optimizer (Adam, lr 1e-3, weight decay 1e-4), batch size, gradient clipping, LR schedule, early-stopping rule and seed. They differ in dropout (0.1 for the GRU, 0.3 for Graph WaveNet, the paper's value) and in the epoch cap (40 vs 48). Graph WaveNet is adapted from the authors' MIT-licensed code; [CI3 §3](Project_check_in_3/check-in-3.md#3-model-graph-wavenet) lists what we changed.
<!-- source: Project_check_in_3/figures/cost.csv; Project_check_in_3/logs/*/config.json; Project_check_in_2/logs/gru_h64/config.json -->

## 5. Results

### 5.1 Main table (test split, 6,832 windows)

| Model | 15 min MAE | RMSE | MAPE (%) | 30 min MAE | RMSE | MAPE (%) | 60 min MAE | RMSE | MAPE (%) |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 3.71 | 7.47 | 8.94 | 4.62 | 9.64 | 11.48 | 6.14 | 12.61 | 15.69 |
| Historical average | 4.19 | 7.86 | 13.06 | 4.19 | 7.86 | 13.06 | 4.19 | 7.86 | 13.06 |
| GRU (CI2) | 2.99 | 5.89 | 8.03 | 3.60 | 7.28 | 10.32 | 4.46 | 8.95 | 13.76 |
| Graph WaveNet, no-graph | 2.98 | 5.91 | 7.92 | 3.58 | 7.30 | 10.22 | 4.44 | 8.98 | 13.71 |
| **Graph WaveNet, full** | **2.70** | **5.16** | **7.06** | **3.07** | **6.18** | **8.46** | **3.48** | **7.23** | **9.99** |
<!-- source: figures/final/results_table.csv (notebooks/final_summary.ipynb §1, from checkpoints/*/test_preds.npz); identical to Project_check_in_2/logs/gru_h64/test_metrics.json and Project_check_in_3/logs/gwnet_*/test_metrics.json (asserted in the notebook) -->

Graph WaveNet is best on every metric at every horizon. Relative to the GRU its MAE is 0.30, 0.53 and 0.985 mph lower (10%, 15% and 22%). The no-graph network is within 0.03 mph of the GRU everywhere, and its RMSE is slightly worse.
<!-- source: notebooks/final_summary.ipynb §1 (figures/final/final_numbers.json, "mae_delta_full_minus_gru") -->

### 5.2 Error grows with the horizon, and so does the gap
![MAE by horizon](figures/final/F1_mae_by_horizon.png)

The GRU and the no-graph network are indistinguishable at every horizon and cross above the historical average from 50 minutes on. Graph WaveNet stays below it everywhere, and its advantage over the GRU grows from 0.15 mph at 5 minutes to 0.985 mph at 60. A spatial mechanism predicts this pattern: at 5 minutes the sensor's own last reading says almost everything, while at 60 minutes the traffic that will arrive is still upstream or downstream.
<!-- source: figures/final/mae_by_horizon.csv -->

The improvement is not carried by a few sensors. Graph WaveNet has a lower MAE than the GRU at 99.5% of the sensors at 15 and 30 minutes and at all 207 at 60 minutes, with a median gain of 0.93 mph at 60 minutes.
<!-- source: Project_check_in_3/figures/share_sensors_better.csv -->

### 5.3 Congested vs free-flow targets
![congested vs free-flow](figures/final/F2_congested_vs_free.png)

| Horizon | Regime (share of targets) | Persistence | HA | GRU | GWN no-graph | GWN full |
|---|---|---|---|---|---|---|
| 15 min | congested < 40 mph (12.4%) | 7.341 | 12.899 | 7.448 | 7.350 | **6.364** |
| 15 min | free-flow (87.6%) | 3.203 | 2.964 | 2.366 | 2.366 | **2.179** |
| 30 min | congested | 9.674 | 12.900 | 10.182 | 10.085 | **7.975** |
| 30 min | free-flow | 3.905 | 2.964 | 2.670 | 2.666 | **2.377** |
| 60 min | congested | 13.418 | 12.905 | 14.456 | 14.461 | **9.704** |
| 60 min | free-flow | 5.117 | 2.965 | 3.056 | 3.024 | **2.602** |
<!-- source: figures/final/mae_congested_vs_free.csv -->

Congested targets are one in eight, but this is where the models separate. In congestion the GRU was worse than persistence at every horizon; Graph WaveNet beats persistence at all three and cuts the 60-minute congested error by a third (14.46 to 9.70 mph). Congestion is still the hard regime: at 60 minutes its error is 3.7 times the free-flow error.

*Rounding note:* Check-in 2 printed HA's 60-minute congested and free-flow MAE as 12.91 and 2.97; Check-in 3 printed 12.90 and 2.96. Both come from the same stored values, 12.905 and 2.965, which this table shows to three decimals.
<!-- source: Project_check_in_2/figures/mae_congested_vs_free.csv; Project_check_in_3/figures/mae_congested_vs_free.csv -->

### 5.4 Cost

| Model | Parameters | Epochs (best) | s / epoch | Training (min) | Inference, all 6,832 test windows (s) |
|---|---|---|---|---|---|
| GRU | 51,340 | 40 (40) | 27.3 | 18.2 | 3.8 |
| GWN no-graph | 247,724 | 48 (41) | 65.8 | 52.6 | 4.9 |
| GWN full | 301,016 | 36 (28) | 117.5 | 70.5 | 10.7 |
<!-- source: Project_check_in_3/figures/cost.csv (from Project_check_in_*/logs/*/summary.json and metrics.csv); Apple M3 Pro, MPS backend -->

Graph WaveNet costs 3.9 times the GRU's training time, 2.8 times its inference time and 5.9 times its parameters. In absolute terms all three are small: the whole test month is forecast in about 11 seconds on a laptop GPU (about 2 minutes on CPU).
<!-- source: Project_check_in_3/figures/cost.csv; CPU time measured for README path 2 -->

### 5.5 Published reference (not directly comparable)

| Published (Wu et al. 2019, Table 2) | 15 min MAE | RMSE | MAPE (%) | 30 min MAE | RMSE | MAPE (%) | 60 min MAE | RMSE | MAPE (%) |
|---|---|---|---|---|---|---|---|---|---|
| DCRNN (Li et al. 2018) | 2.77 | 5.38 | 7.30 | 3.15 | 6.45 | 8.80 | 3.60 | 7.60 | 10.50 |
| Graph WaveNet (Wu et al. 2019) | 2.69 | 5.15 | 6.90 | 3.07 | 6.22 | 8.37 | 3.53 | 7.37 | 10.01 |
<!-- source: Project_check_in_3/figures/published_reference.csv -->

Both papers window the data before splitting, so their test sets differ from ours by a few windows at each boundary. With that caveat, our Graph WaveNet is within 0.05 mph MAE of the published model at every horizon after at most 48 epochs (the paper trains for 100), which we take as evidence that the reimplementation is faithful.

## 6. Ablation: is it the graph?
`gwnet_nograph` keeps every part of Graph WaveNet (inputs, temporal convolutions, skip connections, channel sizes, dropout, optimizer, seed, epoch budget) and replaces each graph convolution with a 1 × 1 convolution, so no information moves between sensors. A unit test ([`Project_check_in_3/scripts/check_gwnet.py`](Project_check_in_3/scripts/check_gwnet.py)) confirms that changing one sensor's input changes only that sensor's output. We split the GRU-to-Graph-WaveNet gain into an architecture step (GRU → no-graph) and a graph step (no-graph → full):

| Slice | GRU | GWN no-graph | GWN full | From architecture | From graph | Graph share |
|---|---|---|---|---|---|---|
| all 12 horizons | 3.593 | 3.576 | 3.024 | 0.017 | 0.551 | 97% |
| 60 min | 4.465 | 4.438 | 3.480 | 0.027 | 0.958 | 97% |
| 60 min, congested | 14.456 | 14.461 | 9.704 | −0.005 | 4.757 | 100% |
<!-- source: figures/final/ablation.csv -->

Almost all of the gain comes from the graph. A dilated convolutional network five times the GRU's size, reading the same per-sensor history, makes essentially the same errors as the GRU: their test errors have a correlation of 0.989. The single-sensor history seems to set a ceiling that more capacity does not raise, and only information from other sensors moves it.

Two qualifications. First, each model was trained once. The four GRU seeds in Check-in 2 spread by at most 0.008 mph at 60 minutes (4.473 ± 0.008), so the 0.017 mph architecture effect is at the edge of seed noise while the graph effect is about 70 times larger. Second, "graph" here means the fixed road graph and the learned adaptive adjacency together. We did not train the fixed-only and adaptive-only variants, so we cannot say how much of the gain needs the real road network. The learned adjacency itself looks nothing like the road graph: 93.0% of its weight falls on pairs that are not road edges, and its strongest edges have a median length of 10.2 km against 1.7 km for road edges ([CI3 §9](Project_check_in_3/check-in-3.md#9-what-the-adaptive-adjacency-learned)).
<!-- source: Project_check_in_3/figures/ci3_numbers.json ("error_corr_with_GRU", "adaptive_adj"); Project_check_in_2/figures/ci2_numbers.json ("seeds"); Project_check_in_2/check-in-2.md §8 -->

## 7. Failure analysis across the project

### 7.1 What Check-in 2 found, and what Graph WaveNet changed
Check-in 2 ended with five failure patterns and a hypothesis: at the GRU's worst sensors, downstream ("out-of-i") road-graph neighbours had already slowed down 1.9 times as often as unrelated sensors (27% vs 14%), so the warning existed but a per-sensor model could not read it. Check-in 3 re-ran each analysis with the same definitions and events:

| CI2 failure | GRU (CI2) | Graph WaveNet | Status |
|---|---|---|---|
| Reacts to sharp drops one horizon late: median lag at 60 min | 12 steps | 4 steps | **Fixed in the typical case.** Crossing earlier than the horizon in 40% of all 9,974 drops (GRU 20%); error in the hour after the drop 15.99 → 11.14 mph. |
| Worse than persistence in congestion (60 min) | 14.46 vs 13.42 | 9.70 | **Fixed.** Now better than persistence at all horizons. |
| Worse than HA in 14 of 24 weekday hours (60 min) | 14 hours | 0 hours | **Fixed.** Morning peak 6.67 → 4.52, evening peak 7.34 → 5.47 mph. |
| All 12 own inputs missing (60 min) | 8.27 vs HA 4.38 | 7.48 | **Partly fixed.** When other sensors are reporting: 10.54 → 5.99. When over 90% of the network is down: 7.88 → 7.74, and all models still lose to HA (4.18). |
| Error concentrated at 10 congested sensors (60-min MAE) | mean 9.30 | mean 6.80 | **Improved, not removed.** All 10 improve, but 9 of them are still among Graph WaveNet's worst 10. |
| The 892 large-error events at those sensors | 24.79 mph | 16.47 mph | **Supports the CI2 hypothesis.** Graph effect −8.31 mph (95% bootstrap CI −9.17 to −7.50); larger when a neighbour had dropped first (−8.71, n = 796) than when none had (−4.97, n = 96). |
<!-- source: Project_check_in_2/figures/ci2_numbers.json ("neighbors", "missing", "tod"); Project_check_in_3/figures/drop_lag.csv; Project_check_in_3/figures/ci3_numbers.json ("tod", "all_missing_split_60", "ci2_worst10", "neighbor_events_graph_effect"); Project_check_in_3/figures/mae_vs_missing.csv -->

The 892 events were selected for large GRU error, so comparing the GRU with Graph WaveNet on them flatters Graph WaveNet. The full vs no-graph comparison above is the fair one, because neither model was involved in choosing the events.

### 7.2 Two example days, before and after
![before and after](figures/final/F3_before_after_examples.png)
<!-- source: figures/final/F3_before_after_examples.png; day MAEs in figures/final/final_numbers.json ("qualitative"); cases chosen by code in Project_check_in_2/figures/qualitative_cases.csv -->

Both days were chosen by code in Check-in 2 and are plotted here at the 60-minute horizon. On the onset day (top; 60-minute day MAE GRU 3.32, Graph WaveNet 2.64), neither model anticipates the drops at about 07:00 and 17:40. The GRU draws each dip about an hour late, after the sensor has recovered; Graph WaveNet produces fewer of these late false dips, which is where its lower error comes from. After the 14-hour network outage (bottom; 13.21 vs 8.38), there is no data from any sensor until 11:00. Once data returns, Graph WaveNet settles on the congested level within about an hour, while the GRU keeps switching between free flow and congestion until mid-afternoon because its own input window is still mostly mean-filled.

### 7.3 Where Graph WaveNet still fails
Check-in 3 selected three new cases by code from Graph WaveNet's own errors ([CI3 §8.1](Project_check_in_3/check-in-3.md#81-three-new-cases-selected-by-code), [`qualitative_gwn_failures.csv`](Project_check_in_3/figures/qualitative_gwn_failures.csv)):

| Case | Sensor, time | Truth / GWN / GRU (mph) | Pattern |
|---|---|---|---|
| (d) worst Graph WaveNet sensor-day | 716960, Wed 2012-06-13 14:20 | 7.9 / 62.2 / 21.4 | Long congestion on a day when HA expects free flow; the forecast keeps reverting to about 62 mph. |
| (e) largest loss to the GRU | 773012, Tue 2012-06-26 07:10 | 62.5 / 22.2 / 63.7 | A false alarm: a neighbour is congested, so the model predicts the breakdown about 30 minutes early. |
| (f) largest single error | 716571, Fri 2012-06-15 17:40 | 4.0 / 69.0 / 68.8 | A collapse with no warning in the sensor's own data (congested in 0.2% of the test set); one neighbour was slow and the model did not act on it. |
<!-- source: Project_check_in_3/figures/qualitative_gwn_failures.csv -->

The pattern generalizes. The top 1% of Graph WaveNet's 60-minute errors (above 35.5 mph) carry 12.4% of its total error. Of these errors, 70% are congested targets (12% of all targets) and 63% are slowdowns at least 20 mph below the historical average (3% of all targets). In 70% of them the model over-predicts speed, missing a slowdown. 43% of them are also in the GRU's top 1%, so much of the hard core is shared. When the sensor's own recent input is still fast before a congested target, the 60-minute error is 17 to 18 mph, against 10.8 when the sensor has already slowed.
<!-- source: Project_check_in_3/figures/gwn_top_errors.csv; Project_check_in_3/figures/gwn_drop_visibility.csv -->

**Is it low graph degree?** No. Graph WaveNet's ten worst sensors have a median total degree of 23.5 against 15 for all sensors, and per-sensor error is nearly uncorrelated with degree (Spearman 0.14). What they share is congestion: 20% to 50% of their targets are below 40 mph. The graph helps high-degree sensors more (1.40 mph in the top degree quartile vs 0.71 in the bottom), but high-degree sensors are also the more congested ones, so the two explanations cannot be separated with this data.
<!-- source: Project_check_in_3/figures/gwn_worst10.csv; Project_check_in_3/figures/ci3_numbers.json ("gwn_worst10") -->

**What Graph WaveNet made worse.** It ignores more short drops than the GRU (it never crosses the midpoint of 48% of drops at 60 minutes, vs 40%); the drops it ignores are mostly brief, which fits a model that averages over neighbours. It produces false alarms like case (e). When the whole network is down it is slightly worse than its own no-graph version (7.74 vs 7.33 mph).
<!-- source: Project_check_in_3/figures/drop_lag.csv; Project_check_in_3/figures/ci3_numbers.json ("drop_duration_steps", "all_missing_split_60") -->

## 8. Limitations
* **One city, four months, one test month.** METR-LA covers 207 sensors from March to June 2012, and the test split (June 2012) contains a multi-day network outage. We have not tested whether the conclusions transfer to other networks or seasons.
* **No incident, weather or event data.** The remaining large errors are unusual slowdowns (§7.3), which are exactly what such exogenous data would explain. With speeds alone, some of them may be unpredictable.
* **The adaptive adjacency ties the model to these 207 sensors.** Its embedding tables have one row per sensor, so the trained model cannot be applied to a new sensor or another city without retraining. The GRU, and a fixed-graph-only Graph WaveNet, do not have this restriction.
* **Compute budget below the paper's.** At most 48 epochs against the paper's 100. The full model stopped early at epoch 36, so this probably cost little, but we did not verify it.
* **One seed per Graph WaveNet model**, and only the GRU's seed spread was measured (§6).
* **An incomplete ablation.** We removed the road graph and the learned adjacency together, and did not run the fixed-only, adaptive-only or shuffled-graph controls that Check-in 2 planned.
* **Plans that changed.** CI1 planned a seq2seq GRU and DCRNN; we used a direct multi-horizon head (no exposure bias, faster to train) and Graph WaveNet (one model gives both the graph and an adaptive adjacency). CI2 also planned to give the CI3 models day of week and per-sensor embeddings, which would have addressed the GRU's loss to HA at 60 minutes for the no-graph model too; we did not, so the no-graph model inherits that weakness.
* **Point forecasts only.** No model gives uncertainty, although the errors are very uneven (§7.3). Predictions are also unbounded (Graph WaveNet's lowest test prediction is −3.9 mph).
<!-- source: Project_check_in_3/check-in-3.md §11; Project_check_in_2/check-in-2.md §6.5 and §7; Project_check_in_3/figures/ci3_numbers.json ("pred_min_max_mph") -->

## 9. Reflection
**What surprised us.**
* **A lookup table beat the GRU at 60 minutes.** Historical average knows the sensor, the weekday and the time. The GRU knew none of these and degraded toward a network-wide mean once the last hour stopped being informative.
* **Architecture alone bought nothing.** We expected a larger, deeper temporal model to help at least a little. It did not: the no-graph Graph WaveNet and the GRU make almost the same errors, and nearly all of the improvement arrived with the other sensors' readings.
* **The neighbour-lead hypothesis held, but it was too narrow.** The graph helps most on events where a neighbour slowed first, as Check-in 2 predicted, but it also helps a lot where no direct neighbour had slowed yet. Through stacked graph layers and the adaptive adjacency, the model uses context from well beyond one hop.
* **The learned adjacency is not a road map.** It is close to uniform with a few long-range links, which complicates the usual reading of adaptive adjacencies as "discovered" road structure.

**What we would do differently.**
* Run the complete ablation (fixed-only, adaptive-only, shuffled graph) and two or three seeds per model from the start; together they cost less than one extra day of laptop compute, and they would answer the questions we now list as open.
* Give every model the same calendar and sensor-identity inputs, so that the ablations isolate one thing at a time.
* Decide the failure-analysis slices (congested regime, drop lag, post-outage windows) in Check-in 1, as we did, but also fix the event-selection rules before seeing any model's errors, to avoid the selection effect in §7.1.

**What the results imply for deployment.**
* The extra cost of the graph model is small in practice (a whole month is forecast in seconds), and it removes the GRU's worst behaviour, reacting to congestion one horizon late.
* It should not run alone. When most of the network is offline, a historical-average fallback beats every neural model (§7.1), and switching on that condition is a one-line rule.
* Its errors are concentrated in rare, unusual slowdowns, where it predicts free flow. For operational use (incident response, routing), those are the events that matter most, so a deployed system would need uncertainty estimates or an incident feed rather than treating the point forecast as reliable.
* A model with a learned per-sensor adjacency has to be retrained whenever sensors are added or replaced.

## 10. Next steps
Ordered by expected value per hour of work:
1. **Separate the two graphs.** Train `--graph-mode fixed` and `--graph-mode adaptive` (the code exists; about 1 to 1.5 hours each). If the fixed road graph keeps most of the gain, drop the adaptive term and get a model that is not tied to these sensors.
2. **Seeds.** Seeds 0 / 1 / 2 for both Graph WaveNet variants, reported as mean ± std.
3. **Outage fallback.** Use historical average when more than 90% of the input window is missing; no retraining needed.
4. **Typical-profile input.** Feed the historical-average speed for the target times as an input, so the model can separate "slow as usual" from "slow and unusual", the regime where its largest errors sit. Cases (d) and (e) are ready-made test cases.
5. **Uncertainty.** Quantile or distributional outputs, evaluated on the congested slice where errors are largest.
6. **Transfer.** Train on METR-LA and test on PEMS-BAY with the fixed-graph model, the only variant that can transfer.

## 11. Reproducibility
The [README](README.md) has three paths with exact commands and measured times:
1. a CPU demo of the committed checkpoints on the first test week (40 s);
2. full test-set evaluation from the committed checkpoints, which reproduces the logged test metrics exactly;
3. full training of each model.

Environment: Python 3.11.16, PyTorch 2.14.0 ([`requirements.txt`](requirements.txt)). Data: METR-LA from the DCRNN release, via the Kaggle mirror documented in [Project_check_in_1/data/README.md](Project_check_in_1/data/README.md).

## 12. Evidence index

| Claim | Figure / table | Source file |
|---|---|---|
| Graph WaveNet has the lowest MAE / RMSE / MAPE at 15 / 30 / 60 min | §5.1 table | `figures/final/results_table.csv`; `Project_check_in_*/logs/*/test_metrics.json` |
| The gap to the GRU grows with the horizon (0.15 → 0.985 mph); GRU worse than HA from 50 min | F1, §5.2 | `figures/final/mae_by_horizon.csv` |
| GWN beats the GRU at 99.5–100% of sensors | §5.2 | `Project_check_in_3/figures/share_sensors_better.csv` |
| Congested 60-min MAE 14.46 → 9.70; GWN beats persistence in congestion | F2, §5.3 | `figures/final/mae_congested_vs_free.csv` |
| 97% of the gain comes from the graph | §6 table | `figures/final/ablation.csv` |
| No-graph and GRU errors correlate at 0.989 | §6 | `Project_check_in_3/figures/ci3_numbers.json` |
| Seed spread of the GRU is ≤ 0.008 mph | §6 | `Project_check_in_2/figures/ci2_numbers.json` ("seeds") |
| Learned adjacency is not the road graph | §6; CI3 `A1_adaptive_adjacency.png` | `Project_check_in_3/figures/ci3_numbers.json` ("adaptive_adj") |
| Median lag behind sharp drops 12 → 4 steps; more ignored drops | §7.1; CI3 `FA2_drop_lag.png` | `Project_check_in_3/figures/drop_lag.csv` |
| Neighbours drop first 1.9× as often (CI2 hypothesis) | CI2 `FA4b_neighbor_lead.png` | `Project_check_in_2/figures/ci2_numbers.json` ("neighbors") |
| Graph effect on the 892 CI2 events: −8.31 mph | §7.1; CI3 `FA5_neighbor_events.png` | `Project_check_in_3/figures/ci3_numbers.json` |
| Graph fills in a missing sensor only if others report | §7.1; CI3 `FA3_mae_vs_missing.png` | `Project_check_in_3/figures/ci3_numbers.json` ("all_missing_split_60") |
| Before/after example days | F3, §7.2 | `figures/final/final_numbers.json` ("qualitative") |
| New failure cases (d), (e), (f) | §7.3; CI3 `Q4`–`Q6` | `Project_check_in_3/figures/qualitative_gwn_failures.csv` |
| Largest errors are unusual slowdowns | §7.3 | `Project_check_in_3/figures/gwn_top_errors.csv` |
| Worst sensors are not low-degree | §7.3; CI3 `FA6_error_vs_degree.png` | `Project_check_in_3/figures/gwn_worst10.csv` |
| Training and inference cost | §5.4 | `Project_check_in_3/figures/cost.csv` |
| EDA findings behind the design | §2 | `Project_check_in_1/check-in-1.md` §3; `Project_check_in_1/notebooks/01_eda.ipynb` |

## References
* Li, Y., Yu, R., Shahabi, C., Liu, Y. *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting.* ICLR 2018. Source of the METR-LA benchmark release and adjacency matrix: <https://github.com/liyaguang/DCRNN> (code MIT-licensed).
* Wu, Z., Pan, S., Long, G., Jiang, J., Zhang, C. *Graph WaveNet for Deep Spatial-Temporal Graph Modeling.* IJCAI 2019. arXiv:1906.00121. Official code: <https://github.com/nnzhan/Graph-WaveNet> (MIT license, Copyright (c) 2019 Zonghan Wu), from which `Project_check_in_3/src/models/gwnet.py` is adapted.
* van den Oord, A. et al. *WaveNet: A Generative Model for Raw Audio.* arXiv:1609.03499, 2016.
* Jagadish, H. V. et al. *Big Data and Its Technical Challenges.* Communications of the ACM 57(7), 2014. Original description of the LA Metro sensor data.

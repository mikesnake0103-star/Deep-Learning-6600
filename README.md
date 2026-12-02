# Forecasting LA highway speeds with Graph WaveNet (METR-LA)

DSAN 6600 (Neural Nets & Advanced Deep Learning), Georgetown, Fall 2026. Final project.

We forecast traffic speed at 207 loop detectors on Los Angeles highways 5 to 60 minutes ahead from the previous hour of readings. Over one semester we audited the data and fixed an evaluation protocol (Check-in 1), trained a GRU that reads one sensor at a time (Check-in 2), found that it reacts to congestion only after the slowdown reaches its own input, and replaced it with Graph WaveNet, which also reads the sensor's neighbours on the road graph (Check-in 3). A version of Graph WaveNet with its graph convolutions removed tells us how much of the improvement comes from the graph itself.

**Headline result:** Graph WaveNet lowers the test MAE from 2.99 / 3.60 / 4.46 mph (GRU) to 2.70 / 3.07 / 3.48 mph at 15 / 30 / 60 minutes, and about 97% of that gain disappears when the graph is removed.

* **Final report:** [final-report.md](final-report.md) ([problem](final-report.md#1-problem-motivation-and-success-criteria) · [data](final-report.md#2-data-and-what-the-eda-changed) · [evaluation](final-report.md#3-evaluation-protocol) · [models](final-report.md#4-models) · [results](final-report.md#5-results) · [ablation](final-report.md#6-ablation-is-it-the-graph) · [failure analysis](final-report.md#7-failure-analysis-across-the-project) · [limitations](final-report.md#8-limitations) · [reflection](final-report.md#9-reflection) · [next steps](final-report.md#10-next-steps) · [evidence index](final-report.md#12-evidence-index))
* **Read first:** [notebooks/final_summary.ipynb](notebooks/final_summary.ipynb)
* **Check-ins:** [1: problem, data, EDA](Project_check_in_1/check-in-1.md) → [2: GRU baseline](Project_check_in_2/check-in-2.md) → [3: Graph WaveNet + ablation](Project_check_in_3/check-in-3.md)
* **Team:** TODO(Mike): names and roles
* **Slides:** TODO(Mike): link · **Video:** TODO(Mike): link

## Results (test split, 6,832 windows, masked MAE in mph)

| Model | 15 min | 30 min | 60 min | 60 min, congested (< 40 mph) | Parameters | Training time |
|---|---|---|---|---|---|---|
| Persistence (last observed value) | 3.71 | 4.62 | 6.14 | 13.42 | 0 | none |
| Historical average (sensor × weekday × time slot) | 4.19 | 4.19 | 4.19 | 12.905 | lookup table | none |
| GRU, one sensor at a time (CI2) | 2.99 | 3.60 | 4.46 | 14.46 | 51,340 | 18.2 min |
| Graph WaveNet without the graph (CI3 ablation) | 2.98 | 3.58 | 4.44 | 14.46 | 247,724 | 52.6 min |
| **Graph WaveNet (CI3)** | **2.70** | **3.07** | **3.48** | **9.70** | 301,016 | 70.5 min |

RMSE, MAPE and the full breakdown are in [final-report.md §5](final-report.md#5-results). Sources: [`figures/final/results_table.csv`](figures/final/results_table.csv), [`figures/final/mae_congested_vs_free.csv`](figures/final/mae_congested_vs_free.csv), [`Project_check_in_3/figures/cost.csv`](Project_check_in_3/figures/cost.csv). Training times are on an Apple M3 Pro laptop (MPS).

![MAE by horizon](figures/final/F1_mae_by_horizon.png)

## Repository map
```
README.md                 this page
final-report.md           the final write-up (one story across all check-ins)
requirements.txt          pinned environment (Python 3.11.16, torch 2.14.0)
checkpoints/              the three trained models used in the report (best.pt, ~3 MB in total)
scripts/demo.py           5-minute CPU demo (path 1 below)
scripts/check_links.py    checks every relative link in the markdown files
notebooks/final_summary.ipynb   final table + figures from saved predictions (read first)
figures/final/            final figures (F1-F3), tables (CSV) and final_numbers.json
Project_check_in_1/       CI1: problem, data audit/EDA, evaluation protocol, non-neural baselines,
                          data download instructions (data/README.md)
Project_check_in_2/       CI2: shared-weight GRU, training/evaluation code, failure analysis
Project_check_in_3/       CI3: Graph WaveNet (+ no-graph ablation), training/evaluation code used by
                          every command below, failure analysis
```
The check-in folders are kept as submitted (graded snapshots). `Project_check_in_3/src/` contains everything the final commands need: CI1's data pipeline and metrics (copied unchanged), the CI2 GRU and the CI3 Graph WaveNet.

## Notebooks

| Notebook | What it shows | Read |
|---|---|---|
| [notebooks/final_summary.ipynb](notebooks/final_summary.ipynb) | final results table, MAE by horizon, congested vs free-flow, ablation, cost, before/after example days | **first** |
| [Project_check_in_3/notebooks/03_ci3_results.ipynb](Project_check_in_3/notebooks/03_ci3_results.ipynb) | Graph WaveNet vs GRU: every CI2 failure analysis re-run, new failure cases, adaptive adjacency | for detail on CI3 |
| [Project_check_in_2/notebooks/02_ci2_results.ipynb](Project_check_in_2/notebooks/02_ci2_results.ipynb) | GRU results, example days, lag at congestion onset, neighbour-lead evidence | for detail on CI2 |
| [Project_check_in_1/notebooks/01_eda.ipynb](Project_check_in_1/notebooks/01_eda.ipynb) | data audit: missing values, outages, 70 mph cap, periodicity, spatial correlation; baselines | for the data |

All four are saved with their outputs. None of them trains a model.

## Setup

### Environment
```bash
conda create -n dsan6600 python=3.11 -y
conda activate dsan6600
pip install -r requirements.txt
python -m ipykernel install --user --name dsan6600     # kernel used by the notebooks
```
CUDA, Apple MPS and CPU all work; the code picks the best available device (`--device cpu` forces CPU).

### Get the data (about 60 MB, needed by every path)
METR-LA has no explicit data license, so it is not in this repository. Download `METR-LA.h5` and `adj_METR-LA.pkl` from the Kaggle mirror [annnnguyen/metr-la-dataset](https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset/data) (browser, or the Kaggle CLI with an API token), then fetch the sensor locations and build the processed cache:
```bash
# from the repo root
pip install kaggle   # only if you use the CLI; needs ~/.kaggle/kaggle.json
kaggle datasets download -d annnnguyen/metr-la-dataset -p Project_check_in_1/data/raw/metr-la-dataset --unzip
cd Project_check_in_1
python scripts/download_data.py                                    # sensor locations + file check
python -c "from src.data import load_processed; load_processed()"  # builds data/processed/ (a few seconds)
cd ..
```
If you download in the browser, unzip so that `Project_check_in_1/data/raw/metr-la-dataset/` contains `METR-LA.h5` and `adj_METR-LA.pkl`. Details and our data-usage stance: [Project_check_in_1/data/README.md](Project_check_in_1/data/README.md).

## How to run

### Path 1: demo (under a minute, laptop CPU)
```bash
python scripts/demo.py
```
Loads the data, builds the test windows, runs the committed GRU and Graph WaveNet checkpoints on CPU over the **first test week** (2,016 of the 6,832 test windows), prints the masked MAE of all four models at 15 / 30 / 60 minutes, and saves `demo_output/demo_prediction.png` (observed speed vs 60-minute forecasts at one sensor). On an Apple M3 Pro it takes about 40 s. Expected output:
```
masked MAE (mph) on 2,016 test windows, 2012-06-04 to 2012-06-11 (CPU)
                     15 min  30 min  60 min
Persistence            3.64    4.51    5.99
Historical average     3.92    3.92    3.92
GRU (CI2)              2.93    3.50    4.32
Graph WaveNet (CI3)    2.63    2.96    3.30
```
These numbers are lower than the full results above because they cover only the first week of the test month; the later weeks include a multi-day network outage and harder days. The models and code are the same as in path 2.

### Path 2: reproduce the reported numbers from the committed checkpoints
```bash
cd Project_check_in_3
for run in gru_h64 gwnet_full gwnet_nograph; do
    python -m src.evaluate --runs-dir ../checkpoints --run-name $run     # writes checkpoints/<run>/test_preds.npz + test_metrics.json
done
cd ..
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dsan6600 notebooks/final_summary.ipynb
```
Scores all 6,832 test windows for each model and then rebuilds the final table and figures. The notebook asserts that the recomputed MAEs equal the test metrics logged when each model was first evaluated. Time on an Apple M3 Pro: about 30 s in total with MPS; with `--device cpu`, 14 s for the GRU, 116 s for Graph WaveNet and 80 s for the no-graph model, plus 5 s for the notebook. The check-in notebooks (`Project_check_in_2/`, `Project_check_in_3/`) read predictions from those folders' own `runs/` directories, so they need path 3 for the corresponding model; their saved outputs are already in the repository.

### Path 3: train each model from scratch
Measured on an Apple M3 Pro (MPS), seed 42. Each command writes `runs/<run>/` (config, per-epoch metrics, `best.pt`, learning curve) inside that check-in folder.

| Model | Command | Measured time |
|---|---|---|
| GRU | `cd Project_check_in_2 && python -m src.train --run-name gru_h64 && python -m src.evaluate --run-name gru_h64` | 18.2 min (40 epochs) |
| Graph WaveNet | `cd Project_check_in_3 && python -m src.train --model gwnet --dropout 0.3 --max-epochs 48 --graph-mode fixed+adaptive --run-name gwnet_full && python -m src.evaluate --run-name gwnet_full` | 70.5 min (early stop at 36 epochs) |
| Graph WaveNet, no graph | same, with `--graph-mode none --run-name gwnet_nograph` | 52.6 min (48 epochs) |

`bash Project_check_in_3/scripts/run_required.sh` (run from `Project_check_in_3/`) trains and evaluates both Graph WaveNet runs in sequence. `Project_check_in_2/scripts/run_extras.sh` trains the GRU seed and no-mask runs reported in CI2 §8 (about 75 min). To put your own runs into the final notebook, copy `runs/<run>/best.pt` over `checkpoints/<run>/best.pt` and repeat path 2. On other hardware the numbers can differ slightly from ours; GPU kernels are not bit-for-bit deterministic.

## Checks
* `python scripts/check_links.py` verifies every relative link and heading anchor in the repository's markdown files.
* `Project_check_in_3/scripts/check_gwnet.py` (run with `PYTHONPATH=.` from `Project_check_in_3/`) checks Graph WaveNet's output shapes for every graph mode and that the no-graph model cannot pass information between sensors.
* `src.evaluate` checks that the persistence and historical-average baselines match CI1's saved probe results on the same windows.

## Licenses and data usage
* **Data:** METR-LA (LA Metro sensor data, Jagadish et al. 2014; benchmark release by Li et al. 2018). No explicit data license; we use it as an academic benchmark and do not redistribute it. See [Project_check_in_1/data/README.md](Project_check_in_1/data/README.md).
* **Graph WaveNet code:** `Project_check_in_3/src/models/gwnet.py` is adapted from [nnzhan/Graph-WaveNet](https://github.com/nnzhan/Graph-WaveNet) (MIT license, Copyright (c) 2019 Zonghan Wu).
* **This repository:** TODO(Mike): choose a license (none is set yet).

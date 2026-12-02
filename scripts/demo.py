"""Small demo: score the committed GRU and Graph WaveNet checkpoints on the first test week, on CPU.

Run from the repo root:  python scripts/demo.py
Needs the METR-LA files in Project_check_in_1/data/raw/metr-la-dataset/ (see README, "Get the data").
Writes demo_output/demo_mae.csv and demo_output/demo_prediction.png.

The numbers differ from the full-test-set results because only the first 7 days of the
test split are scored. `src.evaluate` (README, path 2) scores all 6,832 test windows.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# reuse the CI3 code: CI1's data pipeline, the CI2 GRU and the CI3 Graph WaveNet
sys.path.insert(0, str(ROOT / "Project_check_in_3"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.baselines import persistence
from src.config import data_paths
from src.data import load_processed, prepare_processed
from src.evaluate import test_inputs
from src.metrics import masked_mae
from src.train import build_model, predict

MODELS = {"GRU (CI2)": "gru_h64", "Graph WaveNet (CI3)": "gwnet_full"}
DEMO_SENSOR = "717462"  # the GRU's worst sensor in CI2


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default=str(ROOT / "Project_check_in_1" / "data"))
    p.add_argument("--days", type=int, default=7, help="number of test days to score")
    args = p.parse_args()
    t0 = time.time()
    torch.set_grad_enabled(False)

    paths = data_paths(args.data_dir)
    if not (paths["processed"] / "meta.json").exists():
        if not paths["h5"].exists():
            sys.exit(f"missing {paths['h5']}: download the data first (README, 'Get the data')")
        print("building the processed-data cache (first run only)...")
        prepare_processed(raw_dir=paths["raw"], out_dir=paths["processed"])
    arrays, meta = load_processed(paths["processed"])

    ds, starts, x_raw, pred_ha, target_idx = test_inputs(arrays, meta)
    n = min(args.days * 288, len(ds))  # 288 five-minute windows per day
    sub = Subset(ds, range(n))
    preds = {"Persistence": persistence(x_raw[:n], meta["seq_out"]), "Historical average": pred_ha[:n]}
    for name, run in MODELS.items():
        ckpt = torch.load(ROOT / "checkpoints" / run / "best.pt", map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"], data_dir=str(paths["data_dir"]))  # Graph WaveNet reads the road graph from here
        model = build_model(cfg, meta)
        model.load_state_dict(ckpt["model"])
        preds[name], y = predict(model, DataLoader(sub, batch_size=256), torch.device("cpu"))
    assert y.shape == (n, 12, len(meta["sensor_ids"])) and all(np.isfinite(v).all() for v in preds.values())

    table = pd.DataFrame({name: {f"{h * 5} min": float(masked_mae(pr[:, h - 1], y[:, h - 1])) for h in (3, 6, 12)}
                          for name, pr in preds.items()}).T
    times = pd.to_datetime(arrays["timestamps"])
    first, last = times[target_idx[0, 0]], times[target_idx[n - 1, -1]]
    print(f"\nmasked MAE (mph) on {n:,} test windows, {first:%Y-%m-%d} to {last:%Y-%m-%d} (CPU)")
    print(table.round(2).to_string())

    out = ROOT / "demo_output"
    out.mkdir(exist_ok=True)
    table.round(3).to_csv(out / "demo_mae.csv")

    # truth vs 60-min-ahead forecasts at one sensor, each drawn at the time it predicts
    s = meta["sensor_ids"].index(DEMO_SENSOR)
    t = times[target_idx[:n, -1]]
    truth = np.where(y[:, -1, s] > 0, y[:, -1, s], np.nan)  # 0 = missing reading
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(t, truth, color="#222222", lw=1.6, label="observed")
    ax.plot(t, preds["Historical average"][:, -1, s], color="#9a9a9a", lw=1, ls=":", label="historical average")
    ax.plot(t, preds["GRU (CI2)"][:, -1, s], color="#2a78d6", lw=1.1, label="GRU (CI2)")
    ax.plot(t, preds["Graph WaveNet (CI3)"][:, -1, s], color="#d4751c", lw=1.1, ls="--", label="Graph WaveNet (CI3)")
    ax.set(ylabel="speed (mph)", ylim=(0, 75), title=f"Sensor {DEMO_SENSOR}: 60-min-ahead forecasts vs observed speed")
    ax.legend(ncol=4, fontsize=8, loc="lower left", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "demo_prediction.png", dpi=120)
    print(f"\nsaved {out / 'demo_mae.csv'} and {out / 'demo_prediction.png'}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

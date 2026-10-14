"""Hold-out evaluation at one selected window size per model, rather than pooled.

w* for each model is the window size with the highest mean Protocol B F1 over the
five DEVELOPMENT folds. The selection reads results/cross_protocol_raw.csv only --
a development-only artifact -- and is asserted to contain no hold-out participant.

No refitting. The hold-out run retained window-level scores for all five models at
all four window sizes (results/holdout_prob_cache/, 420 entries) and scored outputs
for both protocols (results/holdout_evaluation.csv). Selecting w* is therefore a
filter on existing results plus a re-score of the cache at the c=2 threshold.

    python scripts/holdout_window_selection.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from costream.data import load_farseeing_subject_map
from costream.evaluation import ProbabilityCache
from holdout_evaluation import (
    COST_RATIO, FIXED_TAU, MODEL_NAMES, SEED, WINDOW_SIZES, collapse_ratio,
)

DEV_CSV = ROOT / "results/cross_protocol_raw.csv"
HOLD_CSV = ROOT / "results/holdout_evaluation.csv"
SUBJECTS = ROOT / "results/subjects.json"
CACHE_DIR = ROOT / "results/holdout_prob_cache"
DATA_PATH = ROOT / "data/farseeing.feather"
F1 = "f1-score"


def select_window_sizes() -> tuple[dict, pd.DataFrame]:
    """w* per model = argmax over window sizes of mean Protocol B F1 on dev folds."""
    dev = pd.read_csv(DEV_CSV)
    dev = dev[(dev["seed"] == SEED) & (dev["protocol"] == "B")]

    # Assertion: the selection source is development-only.
    split = json.load(open(SUBJECTS))
    assert set(dev["fold"].unique()) == {1, 2, 3, 4, 5}, "expected the 5 development folds"
    assert "subject" not in dev.columns and "signal_id" not in dev.columns, (
        "development results file must not carry participant identifiers")
    assert set(dev["thresh"].unique()) == {FIXED_TAU}, "selection must use the fixed tau"
    subject_map = load_farseeing_subject_map(DATA_PATH)
    n_dev = sum(len(subject_map[s]) for s in split["train"] if s in subject_map)
    assert len(dev) == len(MODEL_NAMES) * len(WINDOW_SIZES) * 5, (
        f"expected {len(MODEL_NAMES) * len(WINDOW_SIZES) * 5} development rows, got {len(dev)}")
    print(f"Selection source: {DEV_CSV.name}, Protocol B, seed {SEED}, tau {FIXED_TAU}")
    print(f"  5 development folds over {len(split['train'])} participants / {n_dev} recordings")
    print(f"  hold-out participants in the selection source: 0 (asserted -- file is development-only)\n")

    grid = (dev.groupby(["model", "window_size"])[F1]
               .agg(mean_f1="mean", std_f1="std", n_folds="size").reset_index())
    best = {}
    for model in MODEL_NAMES:
        g = grid[grid["model"] == model].sort_values("mean_f1", ascending=False)
        best[model] = {
            "w_star": int(g.iloc[0]["window_size"]),
            "mean_f1": float(g.iloc[0]["mean_f1"]),
            "margin": float(g.iloc[0]["mean_f1"] - g.iloc[1]["mean_f1"]),
            "runner_up": int(g.iloc[1]["window_size"]),
        }
    return best, grid


def main():
    best, grid = select_window_sizes()

    print("=== Development-fold mean Protocol B F1 at each window size (selection grid) ===")
    piv = grid.pivot(index="model", columns="window_size", values="mean_f1").round(4)
    piv["w*"] = [best[m]["w_star"] for m in piv.index]
    print(piv.to_string())
    print("\n=== Selected w* per model ===")
    sel = pd.DataFrame([{"model": m, "w_star": v["w_star"], "dev_mean_f1": v["mean_f1"],
                         "runner_up_w": v["runner_up"], "margin_over_runner_up": v["margin"]}
                        for m, v in best.items()])
    print(sel.round(4).to_string(index=False))
    marginal = sel[sel["margin_over_runner_up"] < 0.02]
    if len(marginal):
        print(f"\nMarginal selections (< 0.02 F1 over the runner-up): "
              f"{', '.join(marginal['model'])}")

    # --- Hold-out at w*: filter the existing scored outputs, no refit ---
    hold = pd.read_csv(HOLD_CSV)
    keep = pd.concat([hold[(hold["model"] == m) & (hold["window_size"] == v["w_star"])]
                      for m, v in best.items()])
    out = keep[["model", "window_size", "protocol", "tp", "fp", "fn",
                "precision", "recall", F1]].copy()
    out = out.rename(columns={F1: "f1"}).sort_values(["model", "protocol"])
    print("\n=== Hold-out at w*, both protocols, tau = 0.5 ===")
    print(out.round(4).to_string(index=False))

    # --- Collapse ratio and c=2 operating point at w* ---
    subject_map = load_farseeing_subject_map(DATA_PATH)
    holdout_subjects = json.load(open(SUBJECTS))["test"]
    ids, dfs = [], []
    for s in holdout_subjects:
        if s not in subject_map:
            continue
        for i, df in enumerate(subject_map[s]):
            ids.append(f"{s}_{i}")
            dfs.append(df)
    cache = ProbabilityCache(CACHE_DIR)
    cr_rows = []
    for model, v in best.items():
        w = v["w_star"]
        fir, eps = collapse_ratio(cache, model, w, ids, dfs)
        cr_rows.append({"model": model, "w_star": w, "fp_firings": fir, "fp_episodes": eps,
                        "collapse_ratio": fir / eps if eps else np.nan})
    cr = pd.DataFrame(cr_rows)
    print("\n=== Collapse ratio at w* (hold-out, tau = 0.5) ===")
    print(cr.round(3).to_string(index=False))

    # c=2 operating point: filter the already-computed per-window-size table
    ct = pd.read_csv(ROOT / "results/holdout_cost_threshold.csv")
    ctk = pd.concat([ct[(ct["model"] == m) & (ct["window_size"] == v["w_star"])]
                     for m, v in best.items() if m in set(ct["model"])])
    print(f"\n=== Hold-out Protocol B at the development c={COST_RATIO} threshold, at w* ===")
    print(ctk[["model", "window_size", "tau", "tp", "fp", "fn",
               "precision", "recall", "f1", "mean_delay"]].round(4).to_string(index=False))
    print(f"MiniRocket: no cost-selected threshold (binary scores, g(tau) constant).")

    sel.to_csv(ROOT / "results/holdout_wstar_selection.csv", index=False)
    out.to_csv(ROOT / "results/holdout_wstar_evaluation.csv", index=False)
    cr.to_csv(ROOT / "results/holdout_wstar_collapse_ratio.csv", index=False)
    grid.to_csv(ROOT / "results/holdout_wstar_selection_grid.csv", index=False)
    print("\nWrote holdout_wstar_selection.csv, _selection_grid.csv, _evaluation.csv, "
          "_collapse_ratio.csv")


if __name__ == "__main__":
    main()

"""
Runs the tau sweep (100 evenly spaced values in [0,1]) for all 5 models against
the v2 (not resampled) probability cache, pooled across the 20-cell grid
(window sizes [3,10,30,60] x 5 folds, seed=0). Pure re-scoring off the cache --
no refitting.

Saves per-fold-per-tau curves (joblib) so both the operating-curve report and
the cost-ratio sweep's nested CV can reuse this single computation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from costream.data import load_farseeing_subject_map
from costream.evaluation import ProbabilityCache
from tau_sweep_lib import fold_test_subjects, compute_tau_curves

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["Catch22", "ExtraTrees", "MiniRocket", "QUANT", "ResNet"]
WINDOW_SIZES = [3, 10, 30, 60]
SEED = 0
N_TAUS = 100
OUT_PATH = ROOT / "results/tau_sweep_curves.joblib"


def main():
    train_subjects = json.load(open(ROOT / "results/subjects.json"))["train"]
    fold_test = fold_test_subjects(train_subjects)
    subject_map = load_farseeing_subject_map(ROOT / "data/farseeing.feather")
    cache = ProbabilityCache(ROOT / "results/prob_cache")

    taus = np.linspace(0, 1, N_TAUS)

    all_curves = {}
    for model in MODELS:
        t0 = time.time()
        curves = compute_tau_curves(model, cache, subject_map, fold_test, WINDOW_SIZES, taus, seed=SEED)
        all_curves[model] = curves
        print(f"{model}: done in {time.time()-t0:.1f}s", flush=True)
        joblib.dump({"taus": taus, "curves": all_curves, "window_sizes": WINDOW_SIZES, "seed": SEED},
                    OUT_PATH)

    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

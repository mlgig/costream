from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from costream.data import load_farseeing_subject_map
from costream.evaluation import ModelSpec, run_subject_cv, assert_adl_exclusion_zone
from costream.model import get_model_specs

WINDOW_SIZES = [3, 10, 30, 60]
SEEDS = [0]
CV_FOLDS = 5
MODEL_NAMES = ["Catch22", "ExtraTrees", "MiniRocket", "QUANT", "ResNet"]
FIXED_TAU = 0.5
HOLDOUT_FRACTION = 9 / 41 
SPLIT_SEED = 42

DATA_PATH = ROOT / "data/farseeing.feather"
SUBJECTS_PATH = ROOT / "results/subjects.json"
RAW_CSV = ROOT / "results/cross_protocol_raw.csv"
FP_CSV = ROOT / "results/protocol_b_false_positives.csv"
CACHE_DIR = ROOT / "results/prob_cache"


def get_or_make_subject_split(all_subjects: list[str]) -> dict:
    """Load the existing participant split if present, else generate one.

    results/subjects.json is a per-participant identifier list and is
    deliberately not shipped with this repository (see README). If you have
    the exact split used for the paper, drop it in at that path and this will
    use it as-is. Otherwise this generates a fresh, valid (subject-wise, no
    leakage) 32/9 split -- methodologically equivalent, but NOT guaranteed to
    hold out the same 9 participants the paper's numbers were computed against.
    """
    if SUBJECTS_PATH.exists():
        split = json.load(open(SUBJECTS_PATH))
        print(f"Using existing {SUBJECTS_PATH} "
              f"({len(split['train'])} train / {len(split['test'])} test).")
        return split

    train, test = train_test_split(
        sorted(all_subjects), test_size=HOLDOUT_FRACTION, random_state=SPLIT_SEED
    )
    split = {"train": train, "test": test}
    SUBJECTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    json.dump(split, open(SUBJECTS_PATH, "w"))
    print(f"No existing split found -- generated a fresh one and wrote {SUBJECTS_PATH} "
          f"({len(train)} train / {len(test)} test). This will NOT match the paper's "
          f"exact 9-participant hold-out unless you supply the original subjects.json.")
    return split


def already_done(window_size: float, seed: int) -> bool:
    if not RAW_CSV.exists():
        return False
    existing = pd.read_csv(RAW_CSV, usecols=["window_size", "seed"])
    return ((existing["window_size"] == window_size) & (existing["seed"] == seed)).any()


def append_rows(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)


def build_model_specs(seed: int) -> list[ModelSpec]:
    specs = get_model_specs(subset=MODEL_NAMES, random_state=seed)
    return [ModelSpec(name=s.name, estimator=s.estimator) for s in specs]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. FARSEEING is not redistributable and is not "
            f"included in this repository -- see the README's Data Access section "
            f"for how to obtain it and the expected file format."
        )

    full_subject_map = load_farseeing_subject_map(DATA_PATH)
    split = get_or_make_subject_split(list(full_subject_map.keys()))
    train_subjects = split["train"]

    subject_map = {s: full_subject_map[s] for s in train_subjects if s in full_subject_map}
    assert len(subject_map) == len(train_subjects), "some training subjects missing from data"
    n_signals = sum(len(v) for v in subject_map.values())
    print(f"Training cohort: {len(subject_map)} participants, {n_signals} signals "
          f"(hold-out cohort not loaded)")

    # Sanity checks
    sample_dfs = [df for recs in list(subject_map.values())[:10] for df in recs]
    for w in [min(WINDOW_SIZES), max(WINDOW_SIZES)]:
        assert_adl_exclusion_zone(sample_dfs, "mag", "label", window_size=float(w), tolerance=20.0)
    print("assert_adl_exclusion_zone: PASSED at min/max window sizes")

    total_combos = len(WINDOW_SIZES) * len(SEEDS)
    done = 0
    t_start = time.time()

    for window_size in WINDOW_SIZES:
        for seed in SEEDS:
            done += 1
            if already_done(window_size, seed):
                print(f"[{done}/{total_combos}] window_size={window_size} seed={seed}: "
                      f"already in {RAW_CSV.name}, skipping")
                continue

            print(f"[{done}/{total_combos}] window_size={window_size} seed={seed}: running...")
            t0 = time.time()

            model_specs = build_model_specs(seed)
            results = run_subject_cv(
                subject_map,
                model_specs,
                feature_cols=["mag"],
                label_col="label",
                cv=CV_FOLDS,
                random_state=seed,
                window_size=float(window_size),
                step=1.0,
                freq=100,
                activity_threshold=1.4,
                spacing="multiphase",
                tolerance=20.0,
                debounce_secs=60.0,
                verbose=False,
                cache_dir=CACHE_DIR,
                resample=False,  # paper's main result: no RandomOverSampler
            )

            bad_tau = results.loc[results["thresh"] != FIXED_TAU, ["model", "protocol", "thresh"]]
            if len(bad_tau):
                raise RuntimeError(
                    f"Expected fixed tau={FIXED_TAU} for every row but found: "
                    f"{bad_tau.to_dict('records')}"
                )

            false_positives = results.attrs.get("false_positives")

            results["window_size"] = window_size
            results["seed"] = seed
            append_rows(RAW_CSV, results)

            if false_positives is not None and len(false_positives):
                false_positives = false_positives.copy()
                false_positives["window_size"] = window_size
                false_positives["seed"] = seed
                append_rows(FP_CSV, false_positives)

            dt = time.time() - t0
            n_fp = 0 if false_positives is None else len(false_positives)
            print(f"  done in {dt:.1f}s ({len(results)} rows appended, {n_fp} false positives logged)")

    elapsed = time.time() - t_start
    print(f"\nSweep complete in {elapsed / 60:.1f} min. Raw results: {RAW_CSV}")
    print("Reminder: results/protocol_b_false_positives.csv and results/prob_cache/ "
          "are per-signal-identifying / cache-derived respectively -- do not commit "
          "or redistribute them (see README).")


if __name__ == "__main__":
    main()

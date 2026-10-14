"""
Held-out cohort evaluation: the 9 participants / 21 recordings reserved from all
development, tuning and model selection.

Setup, matching the cross-validation sweep exactly except that there is no CV --
each model is fit ONCE per window size on the full development set (32
participants, 124 recordings), seed 0, resampling disabled. That is 5 models x
4 window sizes = 20 fits. Each fitted model is then scored on the held-out
cohort under both protocols at a fixed tau = 0.5, and (for the cost-ratio
c = 2 threshold selected on the development folds) re-scored at that threshold
without refitting.

Nothing here lets hold-out data influence any choice: the window sizes, the
model roster, and the c = 2 thresholds all come from development-only artifacts
that already exist on disk before this script runs. Both invariants are
asserted explicitly below and reported before any result.

Writes results/holdout_evaluation.csv incrementally (resumable at window-size
granularity) and a probability cache under results/holdout_prob_cache/ so the
cost-threshold re-scoring and the collapse ratio need no refit.

Requires FARSEEING access. Not required to reproduce the paper's main results.

    python scripts/holdout_evaluation.py
"""

from __future__ import annotations

import ast
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from costream.data import load_farseeing_subject_map, get_event_starts, extract_streaming_data
from costream.evaluation import (
    CacheKey, ModelSpec, ProbabilityCache, evaluate_models, evaluate_presegmented, train_models,
)
from costream.evaluation.event_detection import evaluate_recording, get_high_confidence_regions, iou
from costream.model import get_model_specs
from costream.segmentation import create_training_data

WINDOW_SIZES = [3, 10, 30, 60]
SEED = 0
MODEL_NAMES = ["Catch22", "ExtraTrees", "MiniRocket", "QUANT", "ResNet"]
FIXED_TAU = 0.5
COST_RATIO = 2
FREQ = 100
STEP = 1.0
TOLERANCE = 20.0
DEBOUNCE_SECS = 60.0
ACTIVITY_THRESHOLD = 1.4
SPACING = "multiphase"
EXCLUSION_TOLERANCE = 20.0

DATA_PATH = ROOT / "data/farseeing.feather"
SUBJECTS_PATH = ROOT / "results/subjects.json"
COST_SWEEP_CSV = ROOT / "results/cost_ratio_sweep.csv"
OUT_CSV = ROOT / "results/holdout_evaluation.csv"
CACHE_DIR = ROOT / "results/holdout_prob_cache"


def assert_split_integrity(dev_subjects, holdout_subjects, subject_map) -> dict:
    """Invariant 1: no hold-out participant may appear in any training set."""
    dev, hold = set(dev_subjects), set(holdout_subjects)
    overlap = dev & hold
    assert not overlap, f"Hold-out participants found in the development set: {sorted(overlap)}"
    assert dev | hold == set(subject_map), (
        "dev + hold-out must partition the cohort exactly; "
        f"unaccounted: {sorted(set(subject_map) ^ (dev | hold))}"
    )
    n_dev_sig = sum(len(subject_map[s]) for s in dev)
    n_hold_sig = sum(len(subject_map[s]) for s in hold)
    return {
        "n_dev_participants": len(dev), "n_dev_recordings": n_dev_sig,
        "n_holdout_participants": len(hold), "n_holdout_recordings": n_hold_sig,
    }


def assert_no_holdout_in_selection() -> dict:
    """Invariant 2: no threshold, window size or model selection may use hold-out data.

    Each selected quantity is traced back to the development-only artifact it
    came from. All three predate this script and none of them were computed
    with hold-out signals in scope.
    """
    assert COST_SWEEP_CSV.exists(), f"{COST_SWEEP_CSV} (development-fold selection) missing"
    cost = pd.read_csv(COST_SWEEP_CSV)
    # cost_ratio_sweep.csv is produced by scripts/cost_ratio_sweep.py from the
    # development-fold probability cache under nested CV: tau for each held-out
    # development fold is chosen on the other four development folds only.
    n_folds_in_selection = len(ast.literal_eval(cost["taus_per_fold"].iloc[0]))
    assert n_folds_in_selection == 5, (
        f"expected 5 development folds behind each selected tau, got {n_folds_in_selection}"
    )
    return {
        "window_sizes": "fixed before hold-out contact (development sweep grid)",
        "model_roster": "fixed five classifiers, library defaults, no selection step",
        "thresholds": f"{COST_SWEEP_CSV.name}, g(tau) maximised on the 5 development folds "
                      f"pooled; no hold-out recording contributes",
    }


def cost_selected_thresholds() -> dict:
    """tau per model selected at c = COST_RATIO on the development folds.

    Uses `tau_pooled_dev`: the single argmax of g(tau) = -(FP + c*FN) over the pooled
    out-of-fold predictions of all 124 development recordings. Not `tau_mean`, which
    averages the five nested-CV argmaxes and can therefore land on a value no fold
    chose (ResNet at c=2 is exactly that case: per-fold taus are bimodal, so the mean
    0.2667 falls between the modes while the pooled argmax 0.3232 is one of them).

    Nested CV remains the right procedure for *reporting* development performance, and
    the counts in cost_ratio_sweep.csv still come from it. Exporting a threshold is a
    different job: there is no held-out development fold left to protect, so all of the
    development data can inform the single value that is carried, unchanged, to the
    hold-out cohort. No hold-out recording participates in this choice.
    """
    cost = pd.read_csv(COST_SWEEP_CSV)
    rows = cost[cost["cost_ratio"].astype(str) == str(COST_RATIO)]
    return {
        r["model"]: {"tau": float(r["tau_pooled_dev"]),
                     "tau_mean": float(r["tau_mean"]), "tau_std": float(r["tau_std"]),
                     "per_fold": ast.literal_eval(r["taus_per_fold"])}
        for _, r in rows.iterrows()
    }


def score_at_tau(cache, model, window_size, signal_ids, signals, events, tau):
    """Re-score cached hold-out confidence maps at an arbitrary tau (no refit)."""
    tp = fp = fn = 0
    delays = []
    for sid, sig, ev in zip(signal_ids, signals, events):
        key = CacheKey(model=model, fold=0, window_size=float(window_size), seed=SEED, signal_id=sid)
        entry = cache.get(key)
        if entry is None:
            continue
        cm, _, _, _, raw = evaluate_recording(
            entry.ts_len, ev, entry.confidence_map(), confidence_thresh=tau,
            window_size=float(window_size), tolerance=TOLERANCE, freq=FREQ, step=STEP,
            debounce_secs=DEBOUNCE_SECS, return_raw_delays=True,
        )
        tn_, fp_, fn_, tp_ = cm.ravel()
        tp += int(tp_); fp += int(fp_); fn += int(fn_)
        delays.extend(raw)
    return tp, fp, fn, (float(np.mean(delays)) if delays else np.nan)


def collapse_ratio(cache, model, window_size, signal_ids, dfs, tau=FIXED_TAU):
    """Raw window-level FP firings per emitted FP episode, on the hold-out.

    Same method as scripts/clustering_lib.py: run the real per-sample debounce
    to get episode onsets, then attribute firing windows to episodes by span
    overlap (a long window crossing a synthetic split point feeds both sides).
    """
    firings = episodes = 0
    window_samples = int(window_size * FREQ)
    tol_samples = int(TOLERANCE * FREQ)
    for sid, df in zip(signal_ids, dfs):
        key = CacheKey(model=model, fold=0, window_size=float(window_size), seed=SEED, signal_id=sid)
        entry = cache.get(key)
        if entry is None:
            continue
        conf_map = entry.confidence_map()
        onsets = get_high_confidence_regions(
            conf_map, threshold=tau, min_interval_secs=DEBOUNCE_SECS, freq=FREQ)
        if onsets is None or len(onsets) == 0:
            continue
        starts = np.array([s for s, _ in entry.indices])
        firing = starts[entry.gamma & (entry.h_full() >= tau)]
        ends = firing + window_samples

        ev = get_event_starts(df["label"].to_numpy())
        gt = []
        if not (isinstance(ev, int) or len(ev) == 0):
            gt = [range(int(e) - FREQ, int(e) + tol_samples) for e in ev]

        for oi, onset in enumerate(onsets):
            lo = int(onset)
            hi = int(onsets[oi + 1]) if oi + 1 < len(onsets) else np.iinfo(np.int64).max
            if any(iou(range(lo, lo + window_samples), g) > 0 for g in gt):
                continue  # true-positive episode
            episodes += 1
            firings += int(((firing < hi) & (ends > lo)).sum())
    return firings, episodes


def metrics(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return precision, recall, f1


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found -- FARSEEING access required.")

    subject_map = load_farseeing_subject_map(DATA_PATH)
    split = json.load(open(SUBJECTS_PATH))
    dev_subjects, holdout_subjects = split["train"], split["test"]

    counts = assert_split_integrity(dev_subjects, holdout_subjects, subject_map)
    provenance = assert_no_holdout_in_selection()

    print("=== Invariant 1: no hold-out participant in any training set ===")
    print(f"  development: {counts['n_dev_participants']} participants, "
          f"{counts['n_dev_recordings']} recordings")
    print(f"  hold-out:    {counts['n_holdout_participants']} participants, "
          f"{counts['n_holdout_recordings']} recordings")
    print("  participant-set intersection: empty (asserted); partition exact (asserted)")
    print("=== Invariant 2: no hold-out data in any selection ===")
    for k, v in provenance.items():
        print(f"  {k}: {v}")
    print()

    dev_dfs = [df for s in dev_subjects for df in subject_map[s]]
    holdout_dfs = [df for s in holdout_subjects for df in subject_map[s]]
    holdout_signals, holdout_events = extract_streaming_data(
        subject_map, holdout_subjects, feature_col="mag", label_col="label")
    holdout_ids = [f"{s}_{i}" for s in holdout_subjects if s in subject_map
                   for i in range(len(subject_map[s]))]
    assert len(holdout_ids) == len(holdout_signals) == len(holdout_dfs)

    cache = ProbabilityCache(CACHE_DIR)
    done_ws = set()
    if OUT_CSV.exists():
        done_ws = set(pd.read_csv(OUT_CSV)["window_size"].unique())

    for window_size in WINDOW_SIZES:
        if window_size in done_ws:
            print(f"[w={window_size}] already in {OUT_CSV.name}, skipping")
            continue
        t0 = time.time()
        print(f"[w={window_size}] building development training set...", flush=True)
        X_train, y_train = create_training_data(
            dev_dfs, feature_cols=["mag"], label_col="label",
            window_size=float(window_size), step=STEP, freq=FREQ,
            signal_thresh=ACTIVITY_THRESHOLD, drop_below_threshold=True,
            spacing=SPACING, exclusion_tolerance=EXCLUSION_TOLERANCE,
            use_post_event_data=True,
        )
        print(f"[w={window_size}] training windows: {X_train.shape}, "
              f"{int((y_train == 1).sum())} fall / {int((y_train == 0).sum())} ADL", flush=True)

        specs = [ModelSpec(name=s.name, estimator=s.estimator)
                 for s in get_model_specs(subset=MODEL_NAMES, random_state=SEED)]
        trained = train_models(X_train, y_train, specs, verbose=False,
                               resample=False, random_state=SEED)
        print(f"[w={window_size}] fitted {len(trained)} models in {time.time()-t0:.0f}s", flush=True)

        prot_a = evaluate_presegmented(
            trained, holdout_dfs, feature_cols=["mag"], label_col="label",
            window_size=float(window_size), step=STEP, freq=FREQ,
            signal_thresh=ACTIVITY_THRESHOLD, drop_below_threshold=True,
            spacing=SPACING, exclusion_tolerance=EXCLUSION_TOLERANCE,
            use_post_event_data=True, verbose=False,
        )
        prot_a["protocol"] = "A"

        prot_b = evaluate_models(
            trained, holdout_signals, holdout_events,
            window_size=float(window_size), step=STEP, freq=FREQ,
            signal_thresh=ACTIVITY_THRESHOLD, tolerance=TOLERANCE,
            debounce_secs=DEBOUNCE_SECS, verbose=False,
            cache=cache, fold=0, seed=SEED, signal_ids=holdout_ids,
        )
        prot_b["protocol"] = "B"

        rows = pd.concat([prot_a, prot_b], ignore_index=True)
        rows["window_size"] = window_size
        rows["seed"] = SEED
        rows["tau"] = FIXED_TAU
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)
        print(f"[w={window_size}] done in {time.time()-t0:.0f}s, {len(rows)} rows appended\n",
              flush=True)

    print("All window sizes complete. Running cost-threshold and collapse-ratio pass...\n",
          flush=True)

    cost_taus = cost_selected_thresholds()
    cost_rows, collapse_rows = [], []
    for window_size in WINDOW_SIZES:
        for model in MODEL_NAMES:
            if model in cost_taus:
                tau = cost_taus[model]["tau"]
                tp, fp, fn, delay = score_at_tau(
                    cache, model, window_size, holdout_ids, holdout_signals, holdout_events, tau)
                p, r, f1 = metrics(tp, fp, fn)
                cost_rows.append({
                    "model": model, "window_size": window_size, "cost_ratio": COST_RATIO,
                    "tau": tau,
                    "tau_mean_dev_folds": cost_taus[model]["tau_mean"],
                    "tau_std_dev_folds": cost_taus[model]["tau_std"],
                    "tp": tp, "fp": fp, "fn": fn,
                    "precision": p, "recall": r, "f1": f1, "mean_delay": delay,
                })
            firings, episodes = collapse_ratio(cache, model, window_size, holdout_ids, holdout_dfs)
            collapse_rows.append({
                "model": model, "window_size": window_size,
                "fp_firings": firings, "fp_episodes": episodes,
                "collapse_ratio": firings / episodes if episodes else np.nan,
            })

    pd.DataFrame(cost_rows).to_csv(ROOT / "results/holdout_cost_threshold.csv", index=False)
    pd.DataFrame(collapse_rows).to_csv(ROOT / "results/holdout_collapse_ratio.csv", index=False)
    print(f"Wrote {OUT_CSV.name}, holdout_cost_threshold.csv, holdout_collapse_ratio.csv")


if __name__ == "__main__":
    main()

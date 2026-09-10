"""
Threshold (tau) sweep off the v2 (not resampled) probability cache -- pure
re-scoring, no refitting, no re-inference. Reuses the real `evaluate_recording`
function (extended with an optional `return_raw_delays` flag) rather than
reimplementing the matching logic, so this can't silently drift from the live
scoring path the way a from-scratch reimplementation could.

Core object: per (model, fold, tau), pooled across that fold's window sizes and
signals: tp, fp, fn (summed raw counts) and the raw per-TP delay list. Folds are
kept separate (not pooled together) so the cost-ratio sweep's nested
cross-validation (select tau on the other folds, evaluate on the held-out one)
has something to select on; the operating-curve report sums across folds itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from costream.data import load_farseeing_subject_map, get_event_starts
from costream.evaluation import CacheKey, ProbabilityCache
from costream.evaluation.event_detection import evaluate_recording

FREQ = 100
STEP = 1.0
DEBOUNCE_SECS = 60.0
TOLERANCE = 20.0
RECORDING_MINUTES = 20.0  # CLAUDE.md: each recording is 20 minutes

SUBJECTS_PATH = ROOT / "results/subjects.json"
DATA_PATH = ROOT / "data/farseeing.feather"


def fold_test_subjects(train_subjects: List[str], cv: int = 5) -> Dict[int, List[str]]:
    subjects = np.array(train_subjects)
    gkf = GroupKFold(n_splits=cv)
    out = {}
    for fold_idx, (_, test_idx) in enumerate(gkf.split(subjects, groups=subjects), start=1):
        out[fold_idx] = subjects[test_idx].tolist()
    return out


def n_recordings_per_fold(fold_test: Dict[int, List[str]], subject_map: dict) -> Dict[int, int]:
    return {
        fold: sum(len(subject_map[s]) for s in subjs if s in subject_map)
        for fold, subjs in fold_test.items()
    }


def compute_tau_curves(
    model: str,
    cache: ProbabilityCache,
    subject_map: dict,
    fold_test: Dict[int, List[str]],
    window_sizes: List[float],
    taus: np.ndarray,
    seed: int,
) -> Dict[int, Dict[float, dict]]:
    """Return {fold: {tau: {'tp': int, 'fp': int, 'fn': int, 'delays': [float,...]}}}.

    Pools across all window_sizes and all of a fold's test signals for each
    (fold, tau) cell. Loads each cached confidence map once and sweeps all taus
    against it in memory (no repeated cache reads).
    """
    result: Dict[int, Dict[float, dict]] = {
        fold: {float(t): {"tp": 0, "fp": 0, "fn": 0, "delays": []} for t in taus}
        for fold in fold_test
    }

    for window_size in window_sizes:
        window_size = float(window_size)
        for fold, subjs in fold_test.items():
            for subj in subjs:
                if subj not in subject_map:
                    continue
                for i, df in enumerate(subject_map[subj]):
                    signal_id = f"{subj}_{i}"
                    key = CacheKey(model=model, fold=int(fold), window_size=window_size,
                                   seed=seed, signal_id=signal_id)
                    entry = cache.get(key)
                    if entry is None:
                        continue

                    conf_map = entry.confidence_map()
                    event_starts = get_event_starts(df["label"].to_numpy())
                    ts_len = entry.ts_len

                    for t in taus:
                        t = float(t)
                        cm, _, _, _, raw_delays = evaluate_recording(
                            ts_len, event_starts, conf_map,
                            confidence_thresh=t, window_size=window_size,
                            tolerance=TOLERANCE, freq=FREQ, step=STEP,
                            debounce_secs=DEBOUNCE_SECS, return_raw_delays=True,
                        )
                        tn, fp, fn, tp = cm.ravel()
                        cell = result[fold][t]
                        cell["tp"] += int(tp)
                        cell["fp"] += int(fp)
                        cell["fn"] += int(fn)
                        cell["delays"].extend(raw_delays)

    return result


def pool_folds(curves: Dict[int, Dict[float, dict]], taus: np.ndarray, folds=None) -> pd.DataFrame:
    """Sum tp/fp/fn/delays across the given folds (default: all) for each tau."""
    folds = folds if folds is not None else list(curves.keys())
    rows = []
    for t in taus:
        t = float(t)
        tp = fp = fn = 0
        delays: List[float] = []
        for fold in folds:
            cell = curves[fold][t]
            tp += cell["tp"]; fp += cell["fp"]; fn += cell["fn"]
            delays.extend(cell["delays"])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append({
            "tau": t, "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "mean_delay": float(np.mean(delays)) if delays else np.nan,
            "n_delays": len(delays),
            "delays": delays,
        })
    return pd.DataFrame(rows)

"""
Collapse ratio: raw window-level false-positive firings collapsed by debounce into
each emitted false-alarm episode, per model. A model firing in isolated singletons
has a ratio near 1; a model firing in bursts has a ratio well above 1.

Reconstructed entirely from the probability cache (no refitting), reusing the same
"frozen models across protocols" fact that let experiments/reconstruct_protocol_a_fp_windows.py
recover Protocol A's window identities: the cached gamma/h_full arrays are the same
window grid `generate_sliding_windows` and `create_training_data` both build.

IMPORTANT, found by validating against the actual `fp` column before trusting this:
clustering on firing-window START times with the same 60s-gap rule does NOT
reproduce `get_high_confidence_regions`'s real episode boundaries. That function
walks the SAMPLE-level confidence map, and a single long window's span can itself
carry a continuous high-confidence run past the 60s debounce interval, forcing a
synthetic new "episode" onset that is not any window's start -- a duration-driven
split, not a firing-driven one. So this module runs the real per-sample algorithm
on the reconstructed confidence map first, then attributes firing windows to the
resulting episodes by SPAN OVERLAP with each episode's [onset_i, onset_{i+1})
bucket (a window whose long span crosses a synthetic split point is attributed to
both sides of it, correctly reflecting that it fed both).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from costream.data import load_farseeing_subject_map, get_event_starts
from costream.evaluation import CacheKey, ProbabilityCache
from costream.evaluation.event_detection import get_high_confidence_regions, iou

FREQ = 100
STEP = 1.0
DEBOUNCE_SECS = 60.0
TOLERANCE = 20.0
FIXED_TAU = 0.5

SUBJECTS_PATH = ROOT / "results/subjects.json"
DATA_PATH = ROOT / "data/farseeing.feather"


def fold_test_subjects(train_subjects: list[str], cv: int = 5) -> dict[int, list[str]]:
    subjects = np.array(train_subjects)
    gkf = GroupKFold(n_splits=cv)
    out = {}
    for fold_idx, (_, test_idx) in enumerate(gkf.split(subjects, groups=subjects), start=1):
        out[fold_idx] = subjects[test_idx].tolist()
    return out


def collapse_ratio_per_model(
    raw_csv: Path, cache_dir: Path, seed: int, window_sizes: list[float], models: list[str],
) -> pd.DataFrame:
    train_subjects = json.load(open(SUBJECTS_PATH))["train"]
    fold_test = fold_test_subjects(train_subjects)
    subject_map = load_farseeing_subject_map(DATA_PATH)
    cache = ProbabilityCache(cache_dir)

    raw = pd.read_csv(raw_csv)
    seeded_b = raw[(raw["seed"] == seed) & (raw["protocol"] == "B") & (raw["window_size"].isin(window_sizes))]
    folds = sorted(seeded_b["fold"].unique())

    rows = []
    for model in models:
        total_fp_firings = 0
        total_fp_episodes = 0

        for window_size in window_sizes:
            window_samples = int(window_size * FREQ)
            tol_samples = int(TOLERANCE * FREQ)

            for fold in folds:
                for subj in fold_test[fold]:
                    if subj not in subject_map:
                        continue
                    for i, df in enumerate(subject_map[subj]):
                        signal_id = f"{subj}_{i}"
                        key = CacheKey(model=model, fold=int(fold), window_size=float(window_size),
                                       seed=seed, signal_id=signal_id)
                        entry = cache.get(key)
                        if entry is None:
                            continue

                        conf_map = entry.confidence_map()
                        onsets = get_high_confidence_regions(
                            conf_map, threshold=FIXED_TAU, min_interval_secs=DEBOUNCE_SECS, freq=FREQ
                        )
                        if onsets is None or len(onsets) == 0:
                            continue

                        starts = np.array([s for s, _ in entry.indices])
                        gamma = entry.gamma
                        h = entry.h_full()
                        firing_mask = gamma & (h >= FIXED_TAU)
                        firing_starts = starts[firing_mask]
                        firing_ends = firing_starts + window_samples

                        event_starts = get_event_starts(df["label"].to_numpy())
                        gt_ranges = []
                        if not (isinstance(event_starts, int) or len(event_starts) == 0):
                            for ep in event_starts:
                                left = int(ep) - FREQ  # current interval: f - 1s
                                right = int(ep) + tol_samples
                                gt_ranges.append(range(left, right))

                        n_onsets = len(onsets)
                        for oi, onset in enumerate(onsets):
                            bucket_start = int(onset)
                            bucket_end = int(onsets[oi + 1]) if oi + 1 < n_onsets else np.iinfo(np.int64).max

                            detection_range = range(bucket_start, bucket_start + window_samples)
                            hit = any(iou(detection_range, gt) > 0 for gt in gt_ranges)
                            if hit:
                                continue

                            overlap = (firing_starts < bucket_end) & (firing_ends > bucket_start)
                            total_fp_firings += int(overlap.sum())
                            total_fp_episodes += 1

        actual_fp = int(seeded_b[seeded_b["model"] == model]["fp"].sum())
        rows.append({
            "model": model,
            "collapse_ratio": total_fp_firings / total_fp_episodes if total_fp_episodes else np.nan,
            "total_fp_firings": total_fp_firings,
            "total_fp_episodes": total_fp_episodes,
            "actual_fp_from_raw_csv": actual_fp,
            "episode_count_check": "OK" if total_fp_episodes == actual_fp else "MISMATCH",
        })

    return pd.DataFrame(rows)

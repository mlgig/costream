"""Export per-recording window and false-alarm counts from the probability caches.

The caches are ~142 MB and hold per-signal scores, so they are not shipped. This
script reduces them to one committed CSV that carries everything the reproduction
notebook needs beyond the existing result files: gate counts, firing counts,
false-alarm firings and episodes, and the 60-second density statistics, for both
cohorts at all four window sizes.

Participant and recording identifiers are replaced by stable pseudonyms (P01..P41,
P01_r0, ...). The bootstrap in the notebook resamples participants, so the cluster
structure has to survive; the real identifiers do not.

Requires FARSEEING and both probability caches. Not required to run the notebook.

    python scripts/export_window_counts.py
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

from costream.data import load_farseeing_subject_map, get_event_starts
from costream.evaluation import CacheKey, ProbabilityCache
from costream.evaluation.event_detection import get_high_confidence_regions, iou
from clustering_lib import fold_test_subjects

FREQ = 100
TAU = 0.5
DEBOUNCE_SECS = 60.0
TOLERANCE = 20.0
SEED = 0
WINDOW_SIZES = [3, 10, 30, 60]
MODELS = ["Catch22", "ExtraTrees", "MiniRocket", "QUANT", "ResNet"]

DATA = ROOT / "data/farseeing.feather"
SUBJECTS = ROOT / "results/subjects.json"
OUT = ROOT / "results/window_counts_by_recording.csv"


def max_in_span(starts, span_samples=60 * FREQ):
    """Largest number of entries falling inside any window of `span_samples`."""
    if len(starts) == 0:
        return 0
    x = np.sort(starts)
    j = best = 0
    for k in range(len(x)):
        while x[k] - x[j] > span_samples:
            j += 1
        best = max(best, k - j + 1)
    return best


def false_alarm_counts(entry, df, window_size):
    """(firings, episodes) for false alarms, matching scripts/clustering_lib.py.

    The real per-sample debounce gives episode onsets; firing windows are then
    attributed to episodes by span overlap, so a long window crossing a split
    point feeds both sides.
    """
    wsamp = int(window_size * FREQ)
    onsets = get_high_confidence_regions(
        entry.confidence_map(), threshold=TAU, min_interval_secs=DEBOUNCE_SECS, freq=FREQ)
    if onsets is None or len(onsets) == 0:
        return 0, 0
    starts = np.array([s for s, _ in entry.indices])
    firing = starts[entry.gamma & (entry.h_full() >= TAU)]
    ends = firing + wsamp

    ev = get_event_starts(df["label"].to_numpy())
    gt = [] if (isinstance(ev, int) or len(ev) == 0) else \
         [range(int(e) - FREQ, int(e) + int(TOLERANCE * FREQ)) for e in ev]

    firings = episodes = 0
    for oi, onset in enumerate(onsets):
        lo = int(onset)
        hi = int(onsets[oi + 1]) if oi + 1 < len(onsets) else np.iinfo(np.int64).max
        if any(iou(range(lo, lo + wsamp), g) > 0 for g in gt):
            continue
        episodes += 1
        firings += int(((firing < hi) & (ends > lo)).sum())
    return firings, episodes


def main():
    subject_map = load_farseeing_subject_map(DATA)
    split = json.load(open(SUBJECTS))
    dev, hold = split["train"], split["test"]
    fold_of = {s: f for f, ss in fold_test_subjects(dev).items() for s in ss}

    # Stable pseudonyms over the whole cohort, independent of the dev/hold split.
    pseudonym = {s: f"P{i:02d}" for i, s in enumerate(sorted(map(str, subject_map)), start=1)}

    caches = {"development": ProbabilityCache(ROOT / "results/prob_cache"),
              "hold-out": ProbabilityCache(ROOT / "results/holdout_prob_cache")}

    rows = []
    for cohort, subjects in [("development", dev), ("hold-out", hold)]:
        cache = caches[cohort]
        for subj in subjects:
            if subj not in subject_map:
                continue
            fold = fold_of[subj] if cohort == "development" else 0
            for i, df in enumerate(subject_map[subj]):
                signal_id = f"{subj}_{i}"
                for window_size in WINDOW_SIZES:
                    for model in MODELS:
                        entry = cache.get(CacheKey(
                            model=model, fold=int(fold), window_size=float(window_size),
                            seed=SEED, signal_id=signal_id))
                        if entry is None:
                            continue
                        starts = np.array([s for s, _ in entry.indices])
                        admissible = starts[entry.gamma]
                        firing = starts[entry.gamma & (entry.h_full() >= TAU)]
                        scores = entry.h_full()[entry.gamma]
                        firings, episodes = false_alarm_counts(entry, df, window_size)
                        rows.append({
                            "cohort": cohort,
                            "participant": pseudonym[str(subj)],
                            "recording": f"{pseudonym[str(subj)]}_r{i}",
                            "model": model,
                            "window_size": window_size,
                            "n_candidate_windows": len(entry.valid_mask),
                            "n_admissible_windows": int(entry.gamma.sum()),
                            "n_firing_windows": int(len(firing)),
                            "mean_score_admissible": float(scores.mean()) if len(scores) else np.nan,
                            "max_admissible_per_60s": max_in_span(admissible),
                            "max_firing_per_60s": max_in_span(firing),
                            "fp_firings": firings,
                            "fp_episodes": episodes,
                            "hours": entry.ts_len / FREQ / 3600.0,
                        })

    out = pd.DataFrame(rows).sort_values(
        ["cohort", "model", "window_size", "participant", "recording"]).reset_index(drop=True)
    assert not out["participant"].str.contains(r"\d{5}").any(), "real identifier leaked"
    out.to_csv(OUT, index=False)

    # The pooled development collapse ratios must still match the shipped file.
    shipped = pd.read_csv(ROOT / "results/collapse_ratio.csv").set_index("model")
    dev_rows = out[out.cohort == "development"].groupby("model")[["fp_firings", "fp_episodes"]].sum()
    recomputed = dev_rows.fp_firings / dev_rows.fp_episodes
    assert np.allclose(recomputed, shipped.loc[recomputed.index, "collapse_ratio"], atol=1e-9), \
        "recomputed development collapse ratios disagree with collapse_ratio.csv"
    assert np.array_equal(dev_rows.fp_episodes.values,
                          shipped.loc[dev_rows.index, "total_fp_episodes"].values)

    print(f"{len(out)} rows  ({out.recording.nunique()} recordings x "
          f"{out.model.nunique()} models x {out.window_size.nunique()} window sizes)")
    print(f"participants: {out.participant.nunique()} "
          f"({out[out.cohort=='development'].participant.nunique()} development, "
          f"{out[out.cohort=='hold-out'].participant.nunique()} hold-out)")
    print("development collapse ratios match collapse_ratio.csv (asserted)")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

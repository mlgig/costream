"""
Same scoring-interval sensitivity diagnostic as experiments/tolerance_diagnostic.py,
re-run against the v2 (not resampled) probability cache: seed=0, window sizes
[3, 10, 30, 60], all 5 models -- 20 cells per model (5 folds x 4 window sizes),
100 cells total. Re-scores cached Protocol B confidence maps under the OLD
interval R = [f-(w+20), f+20) against the current R = [f-1, f+20). Report only --
does not change event_detection.py or any cached data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from costream.data import load_farseeing_subject_map, get_event_starts
from costream.evaluation import CacheKey, ProbabilityCache
from costream.evaluation.event_detection import get_high_confidence_regions, iou

CACHE_DIR = ROOT / "results/prob_cache"
RAW_CSV = ROOT / "results/cross_protocol_raw.csv"
SUBJECTS_PATH = ROOT / "results/subjects.json"
DATA_PATH = ROOT / "data/farseeing.feather"
OUT_CSV = ROOT / "results/tolerance_diagnostic_v2.csv"
OUT_SUMMARY_CSV = ROOT / "results/tolerance_diagnostic_v2_summary.csv"
OUT_MD = ROOT / "results/tolerance_sensitivity_v2.md"

SEED = 0
FREQ = 100
STEP = 1.0
DEBOUNCE_SECS = 60.0
NEW_TOLERANCE = 20.0  # unchanged, right side of the interval in both cases


def fold_test_subjects(train_subjects: list[str], cv: int = 5) -> dict[int, list[str]]:
    subjects = np.array(train_subjects)
    gkf = GroupKFold(n_splits=cv)
    out = {}
    for fold_idx, (_, test_idx) in enumerate(gkf.split(subjects, groups=subjects), start=1):
        out[fold_idx] = subjects[test_idx].tolist()
    return out


def score_with_left_bound(
    ts_len: int,
    event_points,
    confidence_map: np.ndarray,
    left_bound_samples_fn,
    window_size: float,
) -> tuple[int, int, int, int]:
    """Same matching logic as evaluate_recording, but with a swappable left-bound
    formula for the ground-truth range R = [left_bound, f + NEW_TOLERANCE*freq).
    Returns (tp, fp, fn, tn). No delay assertion (deliberately -- the delay bound
    is specific to the current interval and would fire spuriously under the old
    one; this is a report-only diagnostic, not a change to the real scoring path).
    """
    if isinstance(event_points, (int, np.integer)):
        ground_truth_events = [] if event_points == -1 else [int(event_points)]
    else:
        ground_truth_events = [int(e) for e in event_points if e != -1]

    high_conf = get_high_confidence_regions(
        confidence_map, threshold=0.5, min_interval_secs=DEBOUNCE_SECS, freq=FREQ
    )

    step_samples = int(STEP * FREQ)
    window_samples = int(window_size * FREQ)
    n_decision_blocks = max(1, (ts_len - window_samples) // step_samples)

    tol_samples = int(NEW_TOLERANCE * FREQ)
    gt_ranges = []
    for ep in ground_truth_events:
        left = left_bound_samples_fn(ep, window_size)
        right = ep + tol_samples
        gt_ranges.append(range(int(left), int(right)))

    matched = set()
    fp_count = 0
    if high_conf is not None:
        for alarm_idx in high_conf:
            detection_range = range(int(alarm_idx), int(alarm_idx) + window_samples)
            hit = False
            for i, gt_range in enumerate(gt_ranges):
                if iou(detection_range, gt_range) > 0:
                    hit = True
                    matched.add(i)
            if not hit:
                fp_count += 1

    tp_count = len(matched)
    fn_count = len(ground_truth_events) - tp_count
    tn_count = max(0, n_decision_blocks - tp_count - fp_count - fn_count)
    return tp_count, fp_count, fn_count, tn_count


def main():
    train_subjects = json.load(open(SUBJECTS_PATH))["train"]
    fold_test = fold_test_subjects(train_subjects)
    subject_map = load_farseeing_subject_map(DATA_PATH)
    cache = ProbabilityCache(CACHE_DIR)

    raw = pd.read_csv(RAW_CSV)
    seeded_b = raw[(raw["seed"] == SEED) & (raw["protocol"] == "B")]
    models = sorted(seeded_b["model"].unique())
    window_sizes = sorted(seeded_b["window_size"].unique())
    folds = sorted(seeded_b["fold"].unique())

    n_cells_per_model = len(window_sizes) * len(folds)
    print(f"models={models}")
    print(f"window_sizes={window_sizes}, folds={folds}")
    print(f"cells per model: {len(window_sizes)} window sizes x {len(folds)} folds = {n_cells_per_model}")
    print(f"total cells: {n_cells_per_model} x {len(models)} models = {n_cells_per_model * len(models)}\n")

    rows = []
    for model in models:
        for window_size in window_sizes:
            for fold in folds:
                test_subjs = fold_test[fold]
                tp_o = fp_o = fn_o = tn_o = 0

                for subj in test_subjs:
                    if subj not in subject_map:
                        continue
                    for i, df in enumerate(subject_map[subj]):
                        signal_id = f"{subj}_{i}"
                        key = CacheKey(model=model, fold=int(fold), window_size=float(window_size),
                                       seed=SEED, signal_id=signal_id)
                        entry = cache.get(key)
                        if entry is None:
                            continue
                        conf_map = entry.confidence_map()
                        event_starts = get_event_starts(df["label"].to_numpy())

                        tp, fp, fn, tn = score_with_left_bound(
                            entry.ts_len, event_starts, conf_map,
                            left_bound_samples_fn=lambda ep, w: ep - int((w + 20.0) * FREQ),
                            window_size=float(window_size),
                        )
                        tp_o += tp; fp_o += fp; fn_o += fn; tn_o += tn

                f1_old = (2 * tp_o) / (2 * tp_o + fp_o + fn_o) if (2 * tp_o + fp_o + fn_o) else 0.0
                rows.append({
                    "model": model, "fold": int(fold), "window_size": float(window_size),
                    "f1_old_interval": f1_old,
                })

    old_df = pd.DataFrame(rows)

    current = seeded_b[["model", "fold", "window_size", "f1-score"]].rename(
        columns={"f1-score": "f1_current_interval"}
    )
    merged = old_df.merge(current, on=["model", "fold", "window_size"])
    assert len(merged) == n_cells_per_model * len(models), (
        f"Expected {n_cells_per_model * len(models)} merged rows, got {len(merged)}"
    )
    merged["delta"] = merged["f1_old_interval"] - merged["f1_current_interval"]

    per_model = merged.groupby("model").agg(
        mean_delta=("delta", "mean"),
        n_affected=("delta", lambda s: int((s.abs() > 1e-9).sum())),
        n_cells=("delta", "size"),
    ).round(4)

    nonzero = merged[merged["delta"].abs() > 1e-9]
    n_total = len(merged)
    n_affected_total = len(nonzero)
    max_delta = nonzero["delta"].max() if len(nonzero) else 0.0
    max_row = nonzero.loc[nonzero["delta"].idxmax()] if len(nonzero) else None

    print("=== Per-model mean delta (across all 20 cells, including zero-delta cells) ===")
    print(per_model.to_string())
    print()
    print(f"Cells affected: {n_affected_total}/{n_total}")
    print(f"Max single-cell delta: {max_delta:.4f}" +
          (f" ({max_row['model']}, fold={int(max_row['fold'])}, w={max_row['window_size']})"
           if max_row is not None else ""))
    print()
    print("Monotonicity check (old interval is a strict superset -> delta should never be negative):")
    print(f"  min delta = {merged['delta'].min():.6f} " +
          ("(OK, non-negative)" if merged["delta"].min() >= -1e-9 else "VIOLATION -- investigate"))

    merged.to_csv(OUT_CSV, index=False)
    per_model.to_csv(OUT_SUMMARY_CSV)

    lines = [
        "# Scoring-interval sensitivity (v2, not resampled)",
        "",
        "Same diagnostic as results/tolerance_sensitivity.md (v1/resampled), re-run "
        "against the v2 probability cache: seed=0, window sizes [3,10,30,60], all "
        "5 models -- 20 cells per model (5 folds x 4 window sizes), 100 cells "
        "total. Re-scored existing cached confidence maps under the earlier "
        "interval `R = [f-(w+20), f+20)` against the current `R = [f-1, f+20)`. "
        "No refitting, no change to the live scoring path -- report only.",
        "",
        f"**{n_affected_total}/{n_total} cells move.** Max single-cell delta: "
        f"{max_delta:.4f}" +
        (f" ({max_row['model']}, fold={int(max_row['fold'])}, w={max_row['window_size']})."
         if max_row is not None else "."),
        "",
        f"Monotonicity check: min delta = {merged['delta'].min():.6f} " +
        ("(non-negative, as required -- the old interval is a strict superset of "
         "the current one, so F1 can only stay the same or increase)."
         if merged["delta"].min() >= -1e-9 else
         "-- VIOLATION, negative delta found, investigate before trusting this run."),
        "",
        "## Per-model mean delta (across all 20 cells, including zero-delta cells)",
        "",
        "```",
        per_model.to_string(),
        "```",
        "",
        f"Raw per-cell data: `{OUT_CSV.name}` ({n_total} rows).",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_CSV}, {OUT_SUMMARY_CSV}, {OUT_MD}")


if __name__ == "__main__":
    main()

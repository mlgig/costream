from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from costream.data import group_files_by_subject, make_csv_loader
from costream.evaluation import ModelSpec, run_subject_cv

RNG = np.random.default_rng(0)
FREQ = 100
RECORDING_SECONDS = 1200  # 20 minutes, matching real FARSEEING recordings
N_SUBJECTS = 8


def make_synthetic_recording() -> pd.DataFrame:
    """Acceleration magnitude around 1 g with one fall-shaped spike at the
    midpoint. `label` is 0 everywhere except a single 1 at the impact sample."""
    n = RECORDING_SECONDS * FREQ
    mag = RNG.normal(loc=1.0, scale=0.05, size=n).astype(np.float32)

    # Gate-passing ADL activity: short bursts above 1.4 g away from the fall.
    # Without them the admissibility gate discards every negative window.
    width = int(0.4 * FREQ)
    t = np.arange(width)
    burst = (0.8 * np.exp(-0.5 * ((t - width / 2) / (0.08 * FREQ)) ** 2)).astype(np.float32)
    for _ in range(40):
        c = int(RNG.integers(20 * FREQ, n - 20 * FREQ))
        if abs(c - n // 2) < 60 * FREQ:   # stay at least 60 s from the fall
            continue
        mag[c:c + width] += burst

    fall_point = n // 2
    spike_len = int(2.5 * FREQ)
    spike = 1.0 + 2.0 * np.exp(-0.5 * ((np.arange(spike_len) - spike_len / 3) / (FREQ * 0.3)) ** 2)
    start = max(0, fall_point - spike_len // 3)
    end = min(n, start + spike_len)
    mag[start:end] = spike[: end - start].astype(np.float32)

    label = np.zeros(n, dtype=np.int8)
    label[fall_point] = 1
    return pd.DataFrame({"mag": mag, "label": label})


def main():
    with tempfile.TemporaryDirectory() as tmp:
        # Files are named <subject>_<anything>.csv: the subject id is the part
        # before the first underscore or hyphen.
        for i in range(N_SUBJECTS):
            make_synthetic_recording().to_csv(Path(tmp) / f"s{i:03d}_rec1.csv", index=False)
        print(f"Wrote synthetic data: {N_SUBJECTS} recordings, "
              f"{RECORDING_SECONDS / 60:.0f} min each")

        groups = group_files_by_subject(tmp)  # {subject_id: [paths]}
        load = make_csv_loader(feature_cols=["mag"], label_col="label")
        subject_map = {sid: load(paths) for sid, paths in groups.items()}
        assert len(subject_map) == N_SUBJECTS

        model_specs = [
            ModelSpec(name="ExtraTrees", estimator=make_pipeline(
                StandardScaler(), ExtraTreesClassifier(n_estimators=50, random_state=0))),
            ModelSpec(name="LogisticRegression", estimator=make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=500))),
        ]

        print("Running a tiny cross-protocol sweep (2 folds, window_size=10s, "
              "ExtraTrees + LogisticRegression only, no cache)...")
        results = run_subject_cv(
            subject_map, model_specs,
            feature_cols=["mag"], label_col="label",
            cv=2, random_state=0, window_size=10.0, step=1.0, freq=FREQ,
            activity_threshold=1.4, spacing="multiphase",
            tolerance=20.0, debounce_secs=60.0, verbose=False, resample=False,
        )

        assert len(results) == 2 * 2 * 2, f"expected 8 rows (2 models x 2 folds x 2 protocols), got {len(results)}"
        assert set(results["protocol"].unique()) == {"A", "B"}
        assert (results["thresh"] == 0.5).all()

        print("\nResults:")
        print(results[["model", "protocol", "fold", "tp", "fp", "fn", "f1-score"]].to_string(index=False))
        print("\nColumns:", results.columns.tolist())
        print("\nSMOKE TEST PASSED: pipeline runs end to end on synthetic data.")


if __name__ == "__main__":
    main()
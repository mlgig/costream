"""
Synthetic-data smoke test: runs the pipeline end to end on fabricated data shaped
like FARSEEING, to verify an installation without needing real (restricted,
non-redistributable) FARSEEING access.

Generates a small synthetic feather file matching the columns costream actually
reads from data/farseeing.feather (SubjectID, FallID, freq, accel_mag,
fall_point -- the real file also has a tri-axial `accel` column, but nothing in
this pipeline reads it), then runs a tiny cross-protocol sweep (2 folds, 1
window size, 2 fast models) through the same costream code path real
experiments use.

Usage:
    PYTHONPATH=. python experiments/smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from costream.data import load_farseeing_subject_map
from costream.evaluation import ModelSpec, run_subject_cv
from costream.model import get_model_specs

RNG = np.random.default_rng(0)
FREQ = 100
RECORDING_SECONDS = 1200  # 20 minutes, matching real FARSEEING recordings
N_SUBJECTS = 8


def make_synthetic_recording(subject_id: str, fall_id: str) -> dict:
    """One synthetic 20-minute recording: ADL-level noise plus one fall-shaped
    spike at the 10-minute mark, matching farseeing.feather's row schema."""
    n = RECORDING_SECONDS * FREQ
    accel_mag = RNG.normal(loc=1.0, scale=0.05, size=n).astype(np.float32)

    fall_point = n // 2  # 10-minute mark, as in the real dataset
    spike_len = int(2.5 * FREQ)
    spike = 1.0 + 2.0 * np.exp(-0.5 * ((np.arange(spike_len) - spike_len / 3) / (FREQ * 0.3)) ** 2)
    start = max(0, fall_point - spike_len // 3)
    end = min(n, start + spike_len)
    accel_mag[start:end] = spike[: end - start].astype(np.float32)

    return {
        "SubjectID": subject_id, "FallID": fall_id, "freq": FREQ,
        "accel_mag": accel_mag, "fall_point": int(fall_point),
    }


def main():
    rows = [
        make_synthetic_recording(f"synthetic_{i:03d}", f"synthetic_{i:03d}-01")
        for i in range(N_SUBJECTS)
    ]
    df = pd.DataFrame({
        "SubjectID": [r["SubjectID"] for r in rows],
        "FallID": [r["FallID"] for r in rows],
        "freq": [r["freq"] for r in rows],
        # accel (tri-axial raw) omitted: costream.data.farseeing only ever reads
        # accel_mag/freq/fall_point, so it's not needed for the pipeline to run.
        "accel_mag": pd.Series([r["accel_mag"] for r in rows], dtype=object),
        "fall_point": [r["fall_point"] for r in rows],
    })

    with tempfile.TemporaryDirectory() as tmp:
        feather_path = Path(tmp) / "synthetic_farseeing.feather"
        df.to_feather(feather_path)
        print(f"Wrote synthetic data: {N_SUBJECTS} recordings, "
              f"{RECORDING_SECONDS / 60:.0f} min each, to {feather_path}")

        subject_map = load_farseeing_subject_map(feather_path)
        assert len(subject_map) == N_SUBJECTS

        model_specs_raw = get_model_specs(subset=["Catch22", "ExtraTrees"], random_state=0)
        model_specs = [ModelSpec(name=s.name, estimator=s.estimator) for s in model_specs_raw]

        print("Running a tiny cross-protocol sweep (2 folds, window_size=10s, "
              "Catch22 + ExtraTrees only, no cache)...")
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
        print("\nSMOKE TEST PASSED: pipeline runs end to end on synthetic data.")


if __name__ == "__main__":
    main()

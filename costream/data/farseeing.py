"""
FARSEEING-specific loader.

`data/farseeing.feather` (not committed — see CLAUDE.md's "Dataset" section) has one
row per fall recording: `SubjectID`, `freq` (native sampling rate, mostly 100 Hz with
a couple of 20 Hz recordings), `accel_mag` (precomputed magnitude, in g), and
`fall_point` (impact sample index at the recording's *native* rate).

`costream`'s segmentation functions all assume one per-timestep DataFrame per
recording (a feature column plus a label column), grouped into
`subject_map: Dict[str, List[pd.DataFrame]]`. This module is the one place that
bridges the two: resample any non-100 Hz recording up to the common analysis rate
(matching the original `scripts/farseeing.py` behaviour) and turn each impact index
into a single-sample label spike, which is all `create_training_data`'s event-start
detection needs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import pandas as pd
from scipy.signal import resample

__all__ = ["load_farseeing_subject_map"]


def load_farseeing_subject_map(
    path: Union[str, Path] = "data/farseeing.feather",
    target_freq: int = 100,
    feature_col: str = "mag",
    label_col: str = "label",
) -> Dict[str, List[pd.DataFrame]]:
    """Load FARSEEING into the `{subject_id: [DataFrame, ...]}` shape costream expects.

    Each returned DataFrame has one row per sample, with `feature_col` (the
    magnitude signal, resampled to `target_freq` Hz where necessary) and
    `label_col` (all zero except a single 1 at the impact sample — enough for
    `create_training_data`'s 0-to-nonzero event-start detection).
    """
    df = pd.read_feather(path)
    subject_map: Dict[str, List[pd.DataFrame]] = {}

    for _, row in df.iterrows():
        mag = np.asarray(row["accel_mag"], dtype=np.float32)
        freq = int(row["freq"])
        fall_point = int(row["fall_point"])

        if freq != target_freq:
            n_target = int(round(len(mag) * target_freq / freq))
            mag = resample(mag, n_target).astype(np.float32)
            fall_point = int(round(fall_point * target_freq / freq))

        label = np.zeros(len(mag), dtype=np.int8)
        if 0 <= fall_point < len(label):
            label[fall_point] = 1

        rec_df = pd.DataFrame({feature_col: mag, label_col: label})
        subject_map.setdefault(str(row["SubjectID"]), []).append(rec_df)

    return subject_map

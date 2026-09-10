"""
The fixed five-model roster used throughout the cross-protocol comparison (see
CLAUDE.md's "Models" section): Catch22, ExtraTrees, MiniRocket, QUANT, ResNet, all
at library defaults. Ported from the legacy scripts/models.py so the released
package has no dependency on the superseded scripts/ pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from aeon.classification.convolution_based import MiniRocketClassifier
from aeon.classification.deep_learning import ResNetClassifier
from aeon.classification.feature_based import Catch22Classifier
from aeon.classification.interval_based import QUANTClassifier

__all__ = ["ModelSpec", "get_model_specs"]


@dataclass(slots=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    kind: str = "generic"


def _build_template_specs() -> List[ModelSpec]:
    from tensorflow import keras
    from tensorflow.keras.callbacks import EarlyStopping

    early_stop = EarlyStopping(
        monitor="loss", patience=20, min_delta=1e-4, restore_best_weights=True
    )

    return [
        ModelSpec(
            name="ExtraTrees",
            estimator=make_pipeline(
                StandardScaler(),
                SimpleImputer(strategy="mean", missing_values=np.nan),
                ExtraTreesClassifier(n_estimators=150, max_features=0.1, criterion="entropy"),
            ),
            kind="tabular",
        ),
        ModelSpec(
            name="MiniRocket",
            estimator=make_pipeline(
                StandardScaler(),
                SimpleImputer(strategy="mean", missing_values=np.nan),
                MiniRocketClassifier(n_jobs=-1),
            ),
            kind="ts",
        ),
        ModelSpec(
            name="Catch22",
            estimator=make_pipeline(
                StandardScaler(),
                SimpleImputer(strategy="mean", missing_values=np.nan),
                Catch22Classifier(),
            ),
            kind="ts",
        ),
        ModelSpec(
            name="QUANT",
            estimator=make_pipeline(
                StandardScaler(),
                SimpleImputer(strategy="mean", missing_values=np.nan),
                QUANTClassifier(),
            ),
            kind="ts",
        ),
        ModelSpec(
            name="ResNet",
            estimator=make_pipeline(
                SimpleImputer(strategy="mean", missing_values=np.nan),
                ResNetClassifier(
                    metrics=[keras.metrics.F1Score()],
                    file_path="./.keras",
                    callbacks=[early_stop],
                ),
            ),
            kind="dl",
        ),
    ]


def _set_seed(est, seed: int) -> None:
    if hasattr(est, "random_state"):
        est.random_state = seed
    if isinstance(est, Pipeline):
        for _, step in est.steps:
            _set_seed(step, seed)


def get_model_specs(
    *,
    kind: Optional[str] = None,
    subset: Optional[Sequence[str]] = None,
    random_state: Optional[int] = 0,
) -> List[ModelSpec]:
    """Return a fresh, seeded list of ModelSpecs.

    Parameters
    ----------
    kind : filter by the `kind` tag ("ts", "tabular", "dl"); None = no filter.
    subset : explicit list of `name` values to keep; None = keep all five.
    random_state : seed set on every estimator exposing `random_state`
        (including nested pipeline steps); None leaves seeds untouched.
    """
    specs = _build_template_specs()
    if kind is not None:
        specs = [s for s in specs if s.kind == kind]
    if subset is not None:
        want = set(subset)
        specs = [s for s in specs if s.name in want]

    seeded: List[ModelSpec] = []
    for spec in specs:
        est_clone = clone(spec.estimator)
        if random_state is not None:
            _set_seed(est_clone, random_state)
        seeded.append(ModelSpec(name=spec.name, estimator=est_clone, kind=spec.kind))
    return seeded

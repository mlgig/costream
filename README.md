# costream: A Streaming Evaluation Protocol

Evaluate sparse-event detectors on continuous signals the way they are deployed.

Sparse-event detectors are often evaluated on presegmented windows: a window cut at each annotated event, plus windows sampled from event-free signal. A deployed detector instead processes a continuous stream in which events are unlocated. costream implements a streaming protocol. Overlapping window scores are aggregated into a temporal confidence map and thresholded into detection episodes, and each episode emits one timestamped event that is scored against the annotation. It reports what presegmented evaluation cannot, including false alarms per hour of monitoring, detection delay and operating-point trade-offs. It was developed and evaluated on wearable fall detection, where the two protocols agreed on the best method overall but chose different methods in 6 of 20 model-window configurations.

Paper: *costream: A Streaming Evaluation Protocol for Wearable Fall Detection* (AICS 2026), [arXiv:2509.11789](https://arxiv.org/abs/2509.11789).

## Install

```bash
pip install costream
```

The protocol needs only numpy, pandas and scikit-learn. The model roster used in the paper (Catch22, MiniRocket, QUANT, ResNet) is optional:

```bash
pip install "costream[models]"
```

## Quickstart

Put one CSV per recording in a folder. Name each file `<subject>_<anything>.csv`: the subject id is the part before the first underscore or hyphen, and cross-validation splits on subjects. Each file needs a `mag` column (acceleration magnitude, in g) and a `label` column that is 0 everywhere except 1 at the annotated impact sample. You need at least as many subjects as cross-validation folds.

```python
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from costream.data import group_files_by_subject, make_csv_loader
from costream.evaluation import ModelSpec, run_subject_cv

groups = group_files_by_subject("data/")  # {subject_id: [csv paths]}
load = make_csv_loader(feature_cols=["mag"], label_col="label")
subject_map = {sid: load(paths) for sid, paths in groups.items()}

specs = [ModelSpec(name="ExtraTrees", estimator=make_pipeline(
    StandardScaler(), ExtraTreesClassifier(n_estimators=150, random_state=0)))]

results = run_subject_cv(
    subject_map, specs,
    feature_cols=["mag"], label_col="label",
    cv=5, window_size=10.0, step=1.0, freq=100,
    activity_threshold=1.4, spacing="multiphase",
    tolerance=20.0, debounce_secs=60.0, resample=False,
)
print(results[["model", "protocol", "fold", "tp", "fp", "fn", "f1-score"]])
```

Any scikit-learn-style classifier with `fit` and `predict_proba` works. [`scripts/smoke_test.py`](https://github.com/mlgig/costream/blob/main/scripts/smoke_test.py) runs the same pipeline end to end on synthetic data.

## What it computes

Each row of `results` is one model, fold and protocol, at threshold 0.5.

- **Protocol A** scores presegmented windows: a window at the annotated impact against windows from fall-free signal.
- **Protocol B** scores the stream: the model scores every window, scores are aggregated by pointwise maximum, the threshold gives detection episodes, and one detection is emitted per episode.

The two protocols measure different quantities, so compare rankings across them, not absolute F1 values.

| Setting                             | Meaning                                                     | Default |
| ----------------------------------- | ----------------------------------------------------------- | ------- |
| `window_size`, `step`, `freq` | window length (s), step (s), sampling rate (Hz)             | none    |
| `activity_threshold`              | admissibility gate, in the units of `mag`                 | 1.4     |
| `tolerance`                       | `t` in the reference interval `[f - 1, f + t)` seconds  | 20      |
| `debounce_secs`                   | detections closer than this merge into one episode          | 60      |
| `exclusion_tolerance`             | negative windows are drawn outside `[f - (w + t), f + t)` | 20      |

The defaults come from wearable fall detection: a 1.4 g admissibility gate, a reference interval of `[f - 1, f + 20)` seconds and a 60 s merge window. For other events, set `activity_threshold`, `tolerance` and `debounce_secs` to suit your signal and event duration. A window is admissible only if its peak between one and two seconds from its start exceeds `activity_threshold`. Inadmissible windows are excluded from the negative training set and score zero at inference. If your signal is not in g, set the threshold in your units. Otherwise every negative window is dropped and training fails with a single-class error.

## About the paper

Wearable fall detectors are commonly evaluated on presegmented windows, where a fall window is extracted at an annotated impact and non-fall windows are sampled from fall-free signal. However, a deployed detector processes a continuous sensor stream in which the location of a fall is unknown. We specify a streaming evaluation protocol in which a detector traverses an unsegmented recording, aggregates window-level scores into a temporal confidence map, and emits timestamped events that are evaluated against the annotated fall. Holding the dataset, participant-wise splits, window construction and fitted models fixed, we compare presegmented and streaming evaluation on clinically verified real-world falls. The two protocols identify the same best-performing method overall, but select different methods in 6 of 20 model-window configurations, with the divergence associated with differences in the temporal clustering of false alarms. Streaming evaluation also exposes deployment-relevant quantities, including false-alarm rate over elapsed monitoring time, detection delay, and the effect of the decision threshold, that are not captured by per-window evaluation. These results show that evaluation protocol can materially affect conclusions about wearable fall detectors and should be considered when assessing their suitability for continuous monitoring.

## Reproducing the paper

The notebook, scripts and results live in the repository, not in the installed package.

The notebook [`reproduce_paper.ipynb`](https://github.com/mlgig/costream/blob/main/reproduce_paper.ipynb) shows every table and figure the paper reports, rendered on the page, without running anything and without access to FARSEEING. To rerun it, which reads only the CSVs committed under [`results/`](https://github.com/mlgig/costream/tree/main/results) and needs no model refitting:

```bash
pip install -r requirements.txt
pip install -e .
jupyter notebook reproduce_paper.ipynb
```

To regenerate the results from scratch, which requires FARSEEING access, place the data at `data/farseeing.feather` and run:

```bash
python scripts/run_sweep.py
```

FARSEEING is available from its maintainers on request. Its loader is `scripts/farseeing_loader.py`. To check an installation without FARSEEING:

```bash
python scripts/smoke_test.py
```

This runs the full pipeline on fabricated data (not real falls data) to confirm that the install works before you request the real dataset.

## Requirements

Python 3.10 or newer for the package. The exact versions used for the paper are pinned in `requirements.txt` (Python 3.10.18).

## Citation

```bibtex
@inproceedings{aderinola2026costream,
  title     = {costream: A Streaming Evaluation Protocol for Wearable Fall Detection},
  author    = {Aderinola, Timilehin B. and D'Ascanio, Ilaria and Palmerini, Luca and Chiari, Lorenzo and Klenk, Jochen and Becker, Clemens and Caulfield, Brian and Ifrim, Georgiana},
  booktitle = {Proceedings of the Irish Conference on Artificial Intelligence and Cognitive Science (AICS 2026)},
  series    = {Proceedings of Machine Learning Research},
  year      = {2026}
}
```

The volume and pages will be added when the proceedings are published.

## Licence

MIT. See [`LICENSE`](https://github.com/mlgig/costream/blob/main/LICENSE).

## Acknowledgements

This work was supported by Research Ireland under the Government of Ireland Postdoctoral Fellowship Programme (Grant Number: GOIPD/2025/1434).

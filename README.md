# costream: A Streaming Evaluation Protocol for Wearable Fall Detection

*Anonymized for review.*

## Abstract

Wearable fall detectors are commonly evaluated on presegmented windows, where a fall window is extracted at an annotated impact and non-fall windows are sampled from fall-free signal. However, a deployed detector processes a continuous sensor stream in which the location of a fall is unknown. We specify a streaming evaluation protocol in which a detector traverses an unsegmented recording, aggregates window-level scores into a temporal confidence map, and emits timestamped events that are evaluated against the annotated fall. Holding the dataset, participant-wise splits, window construction and fitted models fixed, we compare presegmented and streaming evaluation on clinically verified real-world falls. The two protocols identify the same best-performing method overall, but select different methods in 6 of 20 model-window configurations, with the divergence associated with differences in the temporal clustering of false alarms. Streaming evaluation also exposes deployment-relevant quantities, including false-alarm rate over elapsed monitoring time, detection delay, and the effect of the decision threshold, that are not captured by per-window evaluation. These results show that evaluation protocol can materially affect conclusions about wearable fall detectors and should be considered when assessing their suitability for continuous monitoring.

---

## Repository structure

```
reproduce_paper.ipynb   reads only results/, renders every table and figure
costream/               protocol implementation: windowing, admissibility gate,
                        confidence map, thresholding, event extraction, scoring
scripts/                sweep script + optional cache-dependent regeneration tools
results/                the aggregated CSVs that are shipped (see below)
figures/                generated figures
```



## Reproducing the paper

The notebook [`reproduce_paper.ipynb`](./reproduce_paper.ipynb) already shows every table and figure the paper reports rendered directly on the page, without running anything and without access to FARSEEING. To rerun it:

```bash
pip install -r requirements.txt
jupyter notebook reproduce_paper.ipynb
```

Reads only the CSVs already committed under [`results/`](results). No model refitting is required. Too gegenerate the results from scratch, which requires FARSEEING access:

```bash
python scripts/run_sweep.py
```

The FARSEEING dataset is available upon request from its maintainers. To verify installation without FARSEEING:

```bash
python scripts/smoke_test.py
```

Runs the full pipeline end to end on fabricated data shaped like FARSEEING (not real falls data), to confirm an installation works before requesting real data access.


## Requirements

- Python 3.10
- `pip install -r requirements.txt`

## Citation

Citation details will be provided upon acceptance.

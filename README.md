# Watch Your Step: A Cost-Sensitive Framework for Accelerometer-Based Fall Detection in Real-World Streaming Scenarios

*Anonymized for review.*

## Abstract

Real-time fall detection is crucial for enabling timely interventions and mitigating the severe health consequences of falls, particularly in older adults. However, existing methods often rely on simulated data or assumptions such as prior knowledge of fall events, limiting their real-world applicability. Practical deployment also requires efficient computation and robust evaluation metrics tailored to continuous monitoring.

This paper presents a real-time fall detection framework for continuous monitoring without prior knowledge of fall events. Using over 60 hours of inertial measurement unit (IMU) data from the FARSEEING real-world falls dataset, we employ recent efficient classifiers to compute fall probabilities in streaming mode. To enhance robustness, we introduce a cost-sensitive learning strategy that tunes the decision threshold using a cost function reflecting the higher risk of missed falls compared to false alarms.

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

**A reviewer following this repository's link can see every table and figure the
paper reports rendered directly on the page, without running anything and
without access to FARSEEING** — see `reproduce_paper.ipynb` (committed with its
outputs rendered).

## What is, and isn't, in this repository

**Not included, and not redistributable:**
- The probability cache: a per-second derived representation of restricted
  clinical data.
- Any file with a per-signal or per-participant identifier, including the
  false-positive timestamp log.
- FARSEEING itself, in any form.

**Included:** aggregated CSVs (`results/`) sufficient to regenerate every table
and figure in the paper — per-cell precision/recall/F1/TP/FP/FN, the
collapse-ratio table, the threshold-sweep output, and the cost-ratio-sweep
output. None of these contain a signal or participant identifier.

## Reproducing the paper

```bash
pip install -r requirements.txt
jupyter notebook reproduce_paper.ipynb
```

Reads only the CSVs already committed under `results/`. No FARSEEING access, no
probability cache, and no model refitting are required — every quantity the
paper reports (per-protocol mean F1 and ranks, collapse ratios and protocol
gaps with Wilcoxon p-values, top-1 disagreement and pairwise inversion counts,
operating curves, the cost-sweep results, and the scoring-interval sensitivity
counts) is recomputed from those CSVs when you re-run it.

### Regenerating the results from scratch (optional, not required above)

For anyone with their own FARSEEING access who wants to regenerate the
probability cache and CSVs from the raw signal:

```bash
python scripts/run_sweep.py
```

This is resumable and headless, and writes the per-cell CSV incrementally. It
also (re)generates a probability cache and a per-signal false-positive log
locally — both are `.gitignore`d and must not be committed or redistributed.

### Verifying an installation without FARSEEING

```bash
python scripts/smoke_test.py
```

Runs the full pipeline end to end on fabricated data shaped like FARSEEING (not
real falls data), to confirm an installation works before requesting real data
access.

## Data access

FARSEEING is a real-world falls dataset collected under clinical/ethical
approval and is **not redistributable**. It is not included in this repository
in any form. Access is granted by the FARSEEING consortium through their own
formal data access request process; this repository does not gate or mediate
that process in any way.

**Subset used:** the L5 (fifth lumbar vertebra) sensor placement, 100 Hz —
145 falls from 41 participants. (Two of the 145 recordings are natively
sampled at 20 Hz and are resampled to 100 Hz for analysis; every recording,
regardless of native rate, is a 20-minute capture with the annotated impact at
the 10-minute mark.)

**Expected input format:** `data/farseeing.feather` (pandas/pyarrow feather),
one row per recording, with columns:

| column | type | meaning |
|---|---|---|
| `SubjectID` | str | participant identifier |
| `FallID` | str | recording identifier |
| `freq` | int | native sampling rate (Hz) |
| `accel_mag` | float32 array | acceleration magnitude signal, in g |
| `fall_point` | int | annotated impact sample index, at the recording's native rate |

(The real file also carries a tri-axial `accel` column; nothing in this
pipeline reads it.) `data/` is `.gitignore`d — place `farseeing.feather` there
once you have access.

## Requirements

- Python 3.10
- `pip install -r requirements.txt` (exact pins matching the environment used
  for the paper's results, including `aeon==1.2.0` and `scikit-learn==1.6.1`)

## Citation

Citation details withheld for anonymous review.

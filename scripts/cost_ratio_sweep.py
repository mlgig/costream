from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent ))

from costream.data import load_farseeing_subject_map
from costream.evaluation import ProbabilityCache
from tau_sweep_lib import fold_test_subjects, n_recordings_per_fold, compute_tau_curves, pool_folds, RECORDING_MINUTES

DEFAULT_TAU = 0.5  # the pipeline's actual fixed operating point elsewhere in v2

ROOT = Path(__file__).resolve().parent.parent
CURVES_PATH = ROOT / "results/tau_sweep_curves.joblib"
OUT_CSV = ROOT / "results/cost_ratio_sweep.csv"
OUT_MD = ROOT / "results/cost_ratio_sweep.md"

COST_RATIOS = [1, 2, 3, 5, 10]
MODELS_TO_REPORT = ["Catch22", "ExtraTrees", "QUANT", "ResNet"]  # all continuous-score models
EXCLUDED_MODEL = "MiniRocket"
EXCLUSION_REASON = (
    "MiniRocket excluded: its cached scores take only the values 0.0 and 1.0 "
    "(RidgeClassifierCV has no predict_proba; aeon's MiniRocketClassifier falls "
    "back to one-hot encoding the hard .predict() -- confirmed against all 496 "
    "cached entries). g(tau) = -(FP(tau) + c*FN(tau)) is therefore constant over "
    "tau in (0,1] for every c: cost-based tau selection has nothing to act on."
)


def select_tau_nested_cv(curves: dict, taus: np.ndarray, cost: float) -> dict:
    """Returns {held_out_fold: {'tau': float, 'tp':int,'fp':int,'fn':int,'delays':[...]}}."""
    folds = sorted(curves.keys())
    result = {}
    for held_out in folds:
        train_folds = [f for f in folds if f != held_out]
        best_g, best_tau = -np.inf, None
        for t in taus:
            t = float(t)
            fp_sum = sum(curves[f][t]["fp"] for f in train_folds)
            fn_sum = sum(curves[f][t]["fn"] for f in train_folds)
            g = -(fp_sum + cost * fn_sum)
            if g > best_g:
                best_g = g
                best_tau = t

        held = curves[held_out][best_tau]
        result[held_out] = {
            "tau": best_tau, "tp": held["tp"], "fp": held["fp"], "fn": held["fn"],
            "delays": list(held["delays"]),
        }
    return result


def select_tau_pooled_dev(curves: dict, taus: np.ndarray, cost: float) -> float:
    """Single exportable tau: argmax of g(tau) over ALL development folds pooled.

    This answers a different question from select_tau_nested_cv. Nested CV estimates how
    well cost-sensitive selection *generalises*, so tau must never see the fold it is
    scored on. But when one threshold has to be handed to an unseen cohort there is no
    fold left to protect: every development recording is legitimately available, and
    pooling their out-of-fold predictions uses all 124 of them to make the choice.

    Pooling is preferable to averaging the five nested-CV argmaxes (`tau_mean`), which is
    a mean over a possibly multi-modal set and can land on a tau no fold actually chose.
    Note these are out-of-fold predictions throughout: refitting on all 32 development
    participants and selecting tau on those in-sample scores would be invalid, since
    models such as ExtraTrees separate their own training windows near-perfectly.
    """
    folds = sorted(curves.keys())
    best_g, best_tau = -np.inf, None
    for t in taus:
        t = float(t)
        fp_sum = sum(curves[f][t]["fp"] for f in folds)
        fn_sum = sum(curves[f][t]["fn"] for f in folds)
        g = -(fp_sum + cost * fn_sum)
        if g > best_g:
            best_g, best_tau = g, t
    return best_tau


def main():
    saved = joblib.load(CURVES_PATH)
    taus = saved["taus"]
    window_sizes = saved["window_sizes"]
    seed = saved["seed"]
    assert seed == 0, f"Expected seed=0 (v2 convention) throughout, got {seed}"

    train_subjects = json.load(open(ROOT / "results/subjects.json"))["train"]
    fold_test = fold_test_subjects(train_subjects)
    subject_map = load_farseeing_subject_map(ROOT / "data/farseeing.feather")
    recs_per_fold = n_recordings_per_fold(fold_test, subject_map)
    total_recordings_evaluated = sum(recs_per_fold.values()) * len(window_sizes)
    total_hours = total_recordings_evaluated * (RECORDING_MINUTES / 60.0)

    print(f"Seed used throughout: {seed} (matches v2 convention)")
    print(f"Window sizes: {window_sizes}")
    print(f"False-alarms/hour denominator: {total_hours:.3f} hours "
          f"({total_recordings_evaluated} recording-evaluations = "
          f"{sum(recs_per_fold.values())} unique recordings x {len(window_sizes)} "
          f"window sizes, x {RECORDING_MINUTES} min/recording)")
    print(f"\n{EXCLUSION_REASON}\n")

    
    cache = ProbabilityCache(ROOT / "results/prob_cache")
    default_rows = []
    for model in MODELS_TO_REPORT:
        default_curves = compute_tau_curves(
            model, cache, subject_map, fold_test, window_sizes,
            np.array([DEFAULT_TAU]), seed=seed,
        )
        default_df = pool_folds(default_curves, np.array([DEFAULT_TAU]))
        r = default_df.iloc[0]
        default_rows.append({
            "model": model, "cost_ratio": "default (tau=0.5)",
            "taus_per_fold": [DEFAULT_TAU] * 5,
            "tau_mean": DEFAULT_TAU, "tau_std": 0.0, "tau_pooled_dev": DEFAULT_TAU,
            "tp": int(r["tp"]), "fp": int(r["fp"]), "fn": int(r["fn"]),
            "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
            "fa_per_hour": r["fp"] / total_hours,
            "mean_delay": r["mean_delay"],
        })
    print("=== Default threshold (tau=0.5) baseline, no cost-sensitive tuning ===")
    print(pd.DataFrame(default_rows).drop(columns=["taus_per_fold"]).round(4).to_string(index=False))
    print()

    rows = list(default_rows)
    per_fold_taus = {}
    for model in MODELS_TO_REPORT:
        curves = saved["curves"][model]
        for c in COST_RATIOS:
            selected = select_tau_nested_cv(curves, taus, c)
            per_fold_taus[(model, c)] = {f: selected[f]["tau"] for f in selected}

            tp = sum(v["tp"] for v in selected.values())
            fp = sum(v["fp"] for v in selected.values())
            fn = sum(v["fn"] for v in selected.values())
            delays = [d for v in selected.values() for d in v["delays"]]

            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            fa_per_hour = fp / total_hours
            mean_delay = float(np.mean(delays)) if delays else np.nan

            taus_selected = [selected[f]["tau"] for f in sorted(selected)]
            rows.append({
                "model": model, "cost_ratio": c,
                "taus_per_fold": taus_selected,
                "tau_mean": float(np.mean(taus_selected)), "tau_std": float(np.std(taus_selected)),
                "tau_pooled_dev": select_tau_pooled_dev(curves, taus, c),
                "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall, "f1": f1,
                "fa_per_hour": fa_per_hour, "mean_delay": mean_delay,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(df.drop(columns=["taus_per_fold"]).round(4).to_string(index=False))

    lines = [
        "# Cost-ratio sweep (nested cross-validation)",
        "",
        "For each cost ratio c, tau is selected per held-out fold by maximising "
        "g(tau) = -(FP(tau) + c*FN(tau)) on the OTHER 4 folds only, then evaluated "
        "on the held-out fold at that tau -- proper nested CV, tau never selected "
        "on the data it's scored against. Final metrics pool tp/fp/fn/delays across "
        "all 5 held-out folds. Pure re-scoring off the v2 (not resampled) "
        "probability cache, no refitting.",
        "",
        f"**Seed**: {seed} throughout (matches the rest of v2 -- no multi-seed here).",
        "",
        f"**False-alarms/hour denominator**: {total_hours:.3f} hours "
        f"({total_recordings_evaluated} recording-evaluations = "
        f"{sum(recs_per_fold.values())} unique recordings x {len(window_sizes)} "
        f"window sizes, x {RECORDING_MINUTES} min/recording each).",
        "",
        f"**{EXCLUDED_MODEL} excluded from this sweep.** {EXCLUSION_REASON}",
        "",
        "Each model's table below starts with a `default (tau=0.5)` row: the fixed "
        "operating point used everywhere else in v2 (FIXED_TAU in "
        "experiment.md/experiments/cross_protocol_comparison.ipynb), computed "
        "exactly against the cache rather than read off the nearest point on the "
        "100-tau grid (0.5 isn't itself a grid point). It's the ungrounded "
        "baseline the cost-sensitive rows below it should be read against.",
        "",
        "## All continuous-score models: Catch22, ExtraTrees, QUANT, ResNet",
        "",
        "```",
        df.drop(columns=["taus_per_fold"]).round(4).to_string(index=False),
        "```",
        "",
        "The `tau_pooled_dev` column is a separate quantity and is NOT the threshold the "
        "tp/fp/fn in these rows were scored at. Those come from nested CV, the right "
        "procedure for *reporting development performance*. `tau_pooled_dev` is the single "
        "threshold obtained by maximising g(tau) on all 5 development folds pooled, and "
        "exists to be *exported*: it is the value carried unchanged to the held-out cohort, "
        "where no fold needs protecting and all 124 development recordings are legitimately "
        "available to choose it. Out-of-fold predictions throughout either way.",
        "",
        "## Per-fold selected tau (nested CV -- one tau per held-out fold, not a single value)",
        "",
    ]
    for _, row in df.iterrows():
        if row["cost_ratio"] == "default (tau=0.5)":
            continue  
        lines.append(f"- {row['model']}, c={row['cost_ratio']}: "
                     f"{[round(t, 3) for t in row['taus_per_fold']]}")
    lines += ["", f"Full data: `{OUT_CSV.name}`."]

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_MD}\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()

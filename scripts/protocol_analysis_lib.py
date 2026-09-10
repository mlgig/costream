"""
Reusable core for experiment.md step 5's rank-agreement analysis (Protocol A vs
Protocol B), parameterized by seed and window-size set so it can run identically
against v1 (resampled, seed=1, 7 window sizes) and v2 (not resampled, seed=0,
window sizes [3, 10, 30, 60]) -- and against v1 restricted to v2's window sizes,
for a fair like-for-like comparison.

Every table/figure carries the incommensurability note: per-window F1 (A) and
event-level F1 (B) are not the same quantity. Never compute or report
F1_A - F1_B as a headline number -- only rank agreement between the two
protocols' orderings.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, wilcoxon

METRIC = "f1-score"
CV_FOLDS = 5


def load_pivots(
    df: pd.DataFrame, seed: int, window_sizes: Optional[Sequence[float]] = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pivot_A, pivot_B): index=(fold, window_size), columns=model, values=F1."""
    seeded = df[df["seed"] == seed]
    if window_sizes is not None:
        seeded = seeded[seeded["window_size"].isin(window_sizes)]
    models = sorted(seeded["model"].unique())
    n_window_sizes = seeded["window_size"].nunique()
    expected_cells = CV_FOLDS * n_window_sizes

    pivots = {}
    for protocol in ["A", "B"]:
        sub = seeded[seeded["protocol"] == protocol]
        pivot = sub.pivot_table(index=["fold", "window_size"], columns="model", values=METRIC)
        pivot = pivot[models]
        pivots[protocol] = pivot

    pivot_a, pivot_b = pivots["A"], pivots["B"]
    assert pivot_a.shape == pivot_b.shape == (expected_cells, len(models)), (
        f"Expected {expected_cells} cells x {len(models)} models per protocol, got "
        f"A={pivot_a.shape}, B={pivot_b.shape}. Check every model completed every "
        f"(fold, window_size) cell at seed={seed}."
    )
    assert not pivot_a.isna().any().any(), "Missing values in Protocol A pivot"
    assert not pivot_b.isna().any().any(), "Missing values in Protocol B pivot"
    assert (pivot_a.index == pivot_b.index).all(), "Protocol A/B cells are not aligned"

    return pivot_a, pivot_b


def per_cell_ranking(pivot_a: pd.DataFrame, pivot_b: pd.DataFrame) -> pd.DataFrame:
    models = pivot_a.columns.tolist()
    rows = []
    for idx in pivot_a.index:
        f1_a = pivot_a.loc[idx].to_numpy()
        f1_b = pivot_b.loc[idx].to_numpy()
        tau, _ = kendalltau(f1_a, f1_b)
        rho, _ = spearmanr(f1_a, f1_b)
        top1_a = models[int(np.argmax(f1_a))]
        top1_b = models[int(np.argmax(f1_b))]
        fold, window_size = idx
        rows.append({
            "fold": fold, "window_size": window_size,
            "kendall_tau": tau, "spearman_rho": rho,
            "top1_A": top1_a, "top1_B": top1_b, "top1_agree": top1_a == top1_b,
        })
    return pd.DataFrame(rows)


def pairwise_inversions(pivot_a: pd.DataFrame, pivot_b: pd.DataFrame) -> pd.DataFrame:
    models = pivot_a.columns.tolist()
    rows = []
    for m_i, m_j in combinations(models, 2):
        sign_a = np.sign((pivot_a[m_i] - pivot_a[m_j]).to_numpy())
        sign_b = np.sign((pivot_b[m_i] - pivot_b[m_j]).to_numpy())
        inverted = sign_a != sign_b
        rows.append({
            "model_i": m_i, "model_j": m_j,
            "n_inversions": int(inverted.sum()), "n_cells": len(inverted),
        })
    return pd.DataFrame(rows).sort_values("n_inversions", ascending=False).reset_index(drop=True)


def aggregate_ranking(pivot_a: pd.DataFrame, pivot_b: pd.DataFrame) -> pd.DataFrame:
    agg = pd.DataFrame({
        "mean_f1_A": pivot_a.mean(axis=0), "std_f1_A": pivot_a.std(axis=0),
        "mean_f1_B": pivot_b.mean(axis=0), "std_f1_B": pivot_b.std(axis=0),
    })
    agg["rank_A"] = agg["mean_f1_A"].rank(ascending=False).astype(int)
    agg["rank_B"] = agg["mean_f1_B"].rank(ascending=False).astype(int)
    return agg.sort_values("rank_A")


def per_model_wilcoxon(pivot_a: pd.DataFrame, pivot_b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in pivot_a.columns:
        x, y = pivot_a[model].to_numpy(), pivot_b[model].to_numpy()
        try:
            stat, p = wilcoxon(x, y)
            note = ""
        except ValueError as e:
            stat, p, note = np.nan, np.nan, str(e)
        rows.append({"model": model, "wilcoxon_stat": stat, "p_value": p, "note": note})
    return pd.DataFrame(rows)


def run_mcm(pivot_a: pd.DataFrame, pivot_b: pd.DataFrame, mcm_dir: Path) -> str:
    from aeon.visualisation import create_multi_comparison_matrix

    mcm_dir.mkdir(parents=True, exist_ok=True)
    wide_a = pivot_a.copy(); wide_a.columns = [f"{m}_A" for m in wide_a.columns]
    wide_b = pivot_b.copy(); wide_b.columns = [f"{m}_B" for m in wide_b.columns]
    wide = pd.concat([wide_a, wide_b], axis=1).reset_index(drop=True)

    create_multi_comparison_matrix(
        wide,
        output_dir=str(mcm_dir) + "/",
        png_savename="model_protocol_mcm",
        csv_savename="model_protocol_mcm",
        # Short label: aeon renders this in the small top-left corner cell, and
        # the full incommensurability caveat there collided with the header row
        # at a legible font size. The caveat itself belongs in surrounding
        # text/caption, not squeezed into that cell -- see the markdown cell
        # right before this figure in reproduce_paper.ipynb.
        used_statistic="F1",
        pvalue_correction="Holm",
        # aeon's font_size='auto' resolves to 10 for a 10x10 matrix like this
        # one -- too small to read. fig_size scaled up to match, found by trial
        # (font_size=16 clipped/overlapped at the default auto fig_size).
        font_size=14,
        fig_size=(24, 18),
    )
    return f"MCM figure/csv written to {mcm_dir}"


def write_aggregate_md(agg: pd.DataFrame, path: Path, n_cells: int, seed: int) -> str:
    lines = [
        f"# Aggregate ranking (mean F1 per model per protocol, {n_cells} cells, seed={seed})",
        "", f"> {INCOMMENSURABILITY_NOTE}", "",
        "| model | mean F1 (A) | std (A) | rank (A) | mean F1 (B) | std (B) | rank (B) |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, row in agg.iterrows():
        lines.append(
            f"| {model} | {row['mean_f1_A']:.3f} | {row['std_f1_A']:.3f} | {int(row['rank_A'])} "
            f"| {row['mean_f1_B']:.3f} | {row['std_f1_B']:.3f} | {int(row['rank_B'])} |"
        )
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def classify_outcome(agg: pd.DataFrame, n_top1_disagree: int) -> str:
    rankings_hold = agg.sort_values("rank_A").index.tolist() == agg.sort_values("rank_B").index.tolist()
    substantial_drop = ((agg["mean_f1_A"] - agg["mean_f1_B"]) > 0.1).all()
    if not rankings_hold or n_top1_disagree > 0:
        return "1. Rankings reorder -- presegmented evaluation mispredicts the streaming ordering."
    if substantial_drop:
        return "2. Rankings hold, all models drop substantially -- presegmented evaluation inflates absolute performance without misleading model choice."
    return "3. Rankings hold, changes are uniform -- the null result."


def event_level_precision_recall(
    df: pd.DataFrame, seed: int, window_sizes: Optional[Sequence[float]] = None
) -> pd.DataFrame:
    """Per model: Protocol B (event-level) precision and recall, pooled TP/FP/FN
    across all cells in the given seed/window_sizes selection (sums of raw counts,
    not a mean of per-cell rates) -- to separate a recall failure from a precision
    failure, e.g. for a model with very few false alarms but middling F1.
    """
    seeded = df[df["seed"] == seed]
    if window_sizes is not None:
        seeded = seeded[seeded["window_size"].isin(window_sizes)]

    rows = []
    for model in sorted(seeded["model"].unique()):
        b = seeded[(seeded["model"] == model) & (seeded["protocol"] == "B")]
        tp, fp, fn = b["tp"].sum(), b["fp"].sum(), b["fn"].sum()
        rows.append({
            "model": model,
            "B_precision": tp / (tp + fp) if (tp + fp) else np.nan,
            "B_recall": tp / (tp + fn) if (tp + fn) else np.nan,
            "B_tp": int(tp), "B_fp": int(fp), "B_fn": int(fn),
        })
    return pd.DataFrame(rows)


def positive_rates(df: pd.DataFrame, seed: int, window_sizes: Optional[Sequence[float]] = None) -> pd.DataFrame:
    """Per model: Protocol A window-level positive rate, (TP+FP)/n_windows --
    fraction of ALL test windows predicted positive, a direct readout of how
    trigger-happy the classifier is at the window level.

    Does NOT report a Protocol B "FP per episode" rate here: FP/(TP+FP) at the
    event level is just 1-precision (see `event_level_precision_recall`), not a
    measure of debounce clustering -- see `clustering_lib.collapse_ratio_per_model`
    for the actual firings-collapsed-per-episode metric.
    """
    seeded = df[df["seed"] == seed]
    if window_sizes is not None:
        seeded = seeded[seeded["window_size"].isin(window_sizes)]

    rows = []
    for model in sorted(seeded["model"].unique()):
        a = seeded[(seeded["model"] == model) & (seeded["protocol"] == "A")]
        a_tp, a_fp, a_n = a["tp"].sum(), a["fp"].sum(), a["n_windows"].sum()
        rows.append({
            "model": model,
            "A_window_positive_rate": (a_tp + a_fp) / a_n if a_n else np.nan,
            "A_tp": int(a_tp), "A_fp": int(a_fp), "A_n_windows": int(a_n),
        })
    return pd.DataFrame(rows)


def run_full_analysis(
    raw_csv: Path, seed: int, out_dir: Path, window_sizes: Optional[Sequence[float]] = None,
    label: str = "",
) -> dict:
    """Run the complete step-5 analysis and write all deliverables into out_dir.

    Returns a dict of the computed objects for reuse (e.g. by a comparison report)
    without re-reading files.
    """
    df = pd.read_csv(raw_csv)
    pivot_a, pivot_b = load_pivots(df, seed=seed, window_sizes=window_sizes)
    n_cells = pivot_a.shape[0]

    rank_df = per_cell_ranking(pivot_a, pivot_b)
    rank_df.to_csv(out_dir / "rank_agreement.csv", index=False)

    inv_df = pairwise_inversions(pivot_a, pivot_b)
    inv_df.to_csv(out_dir / "pairwise_inversions.csv", index=False)

    agg = aggregate_ranking(pivot_a, pivot_b)
    agg_text = write_aggregate_md(agg, out_dir / "aggregate_ranking.md", n_cells, seed)

    wilcoxon_df = per_model_wilcoxon(pivot_a, pivot_b)

    try:
        mcm_note = run_mcm(pivot_a, pivot_b, out_dir / "mcm")
    except Exception as e:
        mcm_note = f"MCM generation FAILED: {e!r}"

    n_top1_disagree = int((~rank_df["top1_agree"]).sum())
    n_tau_lt_1 = int((rank_df["kendall_tau"] < 1.0).sum())
    n_tau_lt_half = int((rank_df["kendall_tau"] < 0.5).sum())
    outcome = classify_outcome(agg, n_top1_disagree)
    pos_rates = positive_rates(df, seed=seed, window_sizes=window_sizes)

    print(f"=== {label} ===" if label else "")
    print(agg_text)
    print(f"Per-cell Kendall tau: mean={rank_df['kendall_tau'].mean():.3f} "
          f"std={rank_df['kendall_tau'].std():.3f} min={rank_df['kendall_tau'].min():.3f}")
    print(f"Top-1 disagreement: {n_top1_disagree}/{n_cells}")
    print(f"\n{pos_rates.to_string(index=False)}")
    print(f"\nOutcome: {outcome}")

    summary_lines = [
        f"# Cross-protocol comparison -- SUMMARY {label}".rstrip(), "",
        f"> {INCOMMENSURABILITY_NOTE}", "",
        f"**Outcome: {outcome}**", "",
        f"## Headline numbers ({n_cells} cells, seed={seed})", "",
        f"- Kendall tau-b: mean={rank_df['kendall_tau'].mean():.3f}, "
        f"std={rank_df['kendall_tau'].std():.3f}, min={rank_df['kendall_tau'].min():.3f}",
        f"- Cells with any rank disagreement (tau < 1): {n_tau_lt_1}/{n_cells}",
        f"- Cells with substantial disagreement (tau < 0.5): {n_tau_lt_half}/{n_cells}",
        f"- Top-1 disagreement: {n_top1_disagree}/{n_cells}",
        "", "## Aggregate ranking", "", agg_text,
        "## Window/episode-level positive rates", "",
        "```", pos_rates.to_string(index=False), "```", "",
        "## Pairwise inversions (10 model pairs)", "",
        "```", inv_df.to_string(index=False), "```", "",
        "## Per-model paired Wilcoxon (A vs B)", "",
        "```", wilcoxon_df.to_string(index=False), "```", "",
        "## Notes", "", f"- {mcm_note}",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(summary_lines) + "\n")

    return {
        "pivot_a": pivot_a, "pivot_b": pivot_b, "rank_df": rank_df, "inv_df": inv_df,
        "agg": agg, "wilcoxon_df": wilcoxon_df, "pos_rates": pos_rates,
        "n_top1_disagree": n_top1_disagree, "n_cells": n_cells, "outcome": outcome,
    }

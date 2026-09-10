"""
Paper figure: operating curves from results/operating_curves.csv (v2, seed=0).
Two panels, LNCS single-column sizing.

Left: recall vs tau (the quoted-threshold view). Right: recall vs false alarms
per hour (log x) -- the trade-off curve a reader with an alarm budget actually
needs, since 4.4's argument ("ExtraTrees reaches 0.938 recall at 2.99 FA/h while
QUANT needs 3.41") is a recall-against-alarm-rate relationship that a tau-indexed
panel forces the reader to reconstruct by eye across two curves.

MiniRocket's scores are binary (see results/tolerance_sensitivity.md-adjacent
finding: RidgeClassifierCV has no predict_proba, aeon one-hot-encodes .predict()
instead) -- recall and FA/hour are both constant across every tau in (0,1]. On
the left (tau-indexed) panel that constant is honestly a horizontal line, not a
point at some arbitrary tau. On the right panel there is no tau axis to be
misleading about: MiniRocket has exactly one (FA/hour, recall) pair regardless
of tau, so a single point there is the honest representation, not a simplification.

Run from the repo root:
    PYTHONPATH=src:. python experiments/plot_operating_curves_paper.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from costream.data import load_farseeing_subject_map
from tau_sweep_lib import fold_test_subjects, n_recordings_per_fold, RECORDING_MINUTES

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results/operating_curves.csv"
OUT_PDF = ROOT / "figures/operating_curves.pdf"

LINE_MODELS = ["Catch22", "ExtraTrees", "QUANT", "ResNet"]
# Same fixed categorical order/hues as results/operating_curves.png (validated
# palette, references/palette.md slots 1-5) -- color follows the entity, not
# its rank. Linestyles added so the figure survives greyscale printing.
STYLE = {
    "Catch22":    {"color": "#2a78d6", "linestyle": "-"},
    "ExtraTrees": {"color": "#eb6834", "linestyle": "--"},
    "QUANT":      {"color": "#eda100", "linestyle": "-."},
    "ResNet":     {"color": "#e87ba4", "linestyle": ":"},
}
MINIROCKET_COLOR = "#1baf7a"
MINIROCKET_MARKER = "o"


def confirm_fa_per_hour_denominator() -> float:
    """Recompute the FA/hour denominator fresh from source (not read off the CSV)
    and cross-check it against the CSV's own fp/fa_per_hour ratio before trusting it."""
    train_subjects = json.load(open(ROOT / "results/subjects.json"))["train"]
    fold_test = fold_test_subjects(train_subjects)
    subject_map = load_farseeing_subject_map(ROOT / "data/farseeing.feather")
    recs_per_fold = n_recordings_per_fold(fold_test, subject_map)
    window_sizes = [3, 10, 30, 60]  # v2's swept window sizes (results/operating_curves.md)

    n_unique_recordings = sum(recs_per_fold.values())
    total_recording_evaluations = n_unique_recordings * len(window_sizes)
    total_hours = total_recording_evaluations * (RECORDING_MINUTES / 60.0)

    df = pd.read_csv(CSV_PATH)
    check_row = df[(df["model"] == "Catch22") & (df["tau"] > 0.009) & (df["tau"] < 0.011)].iloc[0]
    back_derived = check_row["fp"] / check_row["fa_per_hour"]
    assert abs(back_derived - total_hours) < 1e-6, (
        f"Denominator mismatch: fresh computation {total_hours} vs CSV-implied {back_derived}"
    )

    print("=== False-alarms/hour denominator (confirmed) ===")
    print(f"Recordings per fold: {recs_per_fold}")
    print(f"Unique recordings across all 5 test folds: {n_unique_recordings}")
    print(f"Window sizes swept: {window_sizes} (x{len(window_sizes)})")
    print(f"Total recording-evaluations: {n_unique_recordings} x {len(window_sizes)} = "
          f"{total_recording_evaluations}")
    print(f"Recording length: {RECORDING_MINUTES} min each")
    print(f"Total hours = {total_recording_evaluations} x ({RECORDING_MINUTES}/60) "
          f"= {total_hours:.6f} hours")
    print(f"Cross-check against CSV (fp/fa_per_hour at Catch22, tau=0.0101): "
          f"{back_derived:.6f} hours -- MATCH")
    print()
    return total_hours


def main():
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    total_hours = confirm_fa_per_hour_denominator()

    df = pd.read_csv(CSV_PATH)
    df = df[df["tau"] > 1e-9]  # drop tau=0.0: every window fires there

    # Some models hit exactly 0 false alarms at high tau (Catch22: 16/99 grid
    # points, ExtraTrees: 16/99, QUANT: 9/99 -- checked directly, not assumed).
    # On a log axis these are silently dropped by matplotlib with no visual
    # indication, which would truncate those lines and could read as missing
    # data rather than a real zero. Floored to half the single-false-positive
    # resolution (1/total_hours is the smallest representable nonzero rate;
    # this is the standard log-scale zero convention), and reported so it's
    # never silently done.
    floor = 0.5 / total_hours
    n_floored = int((df["fa_per_hour"] <= 0).sum())
    if n_floored:
        print(f"NOTE: {n_floored} (model, tau) points have fa_per_hour == 0 exactly "
              f"(zero false alarms observed) -- floored to {floor:.5f}/hr "
              f"(= 0.5 / {total_hours:.3f} total hours, half the single-event "
              f"resolution) for visibility on the log-scale right panel. Data "
              f"file itself (results/operating_curves.csv) is untouched.")
        df.loc[df["fa_per_hour"] <= 0, "fa_per_hour"] = floor
    print()

    plt.rcParams.update({
        "font.size": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,  # embed real (editable/selectable) text, not paths
        "ps.fonttype": 42,
    })

    fig, (ax_recall, ax_tradeoff) = plt.subplots(1, 2, figsize=(4.8, 2.2))

    # --- Left: recall vs tau ---
    for model in LINE_MODELS:
        sub = df[df["model"] == model].sort_values("tau")
        style = STYLE[model]
        ax_recall.plot(sub["tau"], sub["recall"], label=model,
                        color=style["color"], linestyle=style["linestyle"], linewidth=1.4)

    mr = df[df["model"] == "MiniRocket"].sort_values("tau")
    mr_recall = mr["recall"].iloc[0]  # constant across every tau in (0,1] -- checked earlier
    mr_fa = mr["fa_per_hour"].iloc[0]
    assert mr["recall"].nunique() == 1 and mr["fa_per_hour"].nunique() == 1, (
        "MiniRocket expected constant recall/FA -- re-check the binary-score finding "
        "before trusting this panel"
    )
    # Line spanning the full tau range (honest about "constant at every tau"),
    # with the same diamond marker from the right panel placed at intervals
    # along it -- one legend entry carries both facts: flat (untunable) and
    # visually tied to the right panel's point via the shared marker.
    ax_recall.plot(mr["tau"], mr["recall"], color=MINIROCKET_COLOR,
                    linestyle=(0, (1, 1)), linewidth=1.2,
                    marker=MINIROCKET_MARKER, markevery=12, markersize=4.5,
                    label="MiniRocket")

    ax_recall.set_ylabel("Recall")
    ax_recall.set_xlabel(r"Decision threshold $\tau$")
    ax_recall.set_xlim(0.0, 1.0)
    ax_recall.set_ylim(0.0, 1.02)
    ax_recall.legend(loc="lower left", frameon=False, fontsize=7, handlelength=2.2,
                      labelspacing=0.3, borderaxespad=0.2)

    # --- Right: recall vs false alarms/hour (log x) -- the trade-off curve ---
    for model in LINE_MODELS:
        sub = df[df["model"] == model].sort_values("tau")
        style = STYLE[model]
        ax_tradeoff.plot(sub["fa_per_hour"], sub["recall"],
                          color=style["color"], linestyle=style["linestyle"], linewidth=1.4)

    # Same marker, same color as the left panel's MiniRocket point -- no legend
    # entry here (one legend only, on the left), but a reader who notices it's
    # the only point (not a curve) on this panel and traces the shared visual
    # identity back to the left panel's labeled diamond gets exactly the right
    # question: why does this model have a point instead of a curve.
    ax_tradeoff.scatter([mr_fa], [mr_recall], marker=MINIROCKET_MARKER, s=22,
                        color=MINIROCKET_COLOR, zorder=5)

    ax_tradeoff.set_xscale("log")
    ax_tradeoff.set_xlabel("False alarms per hour")
    ax_tradeoff.set_ylabel("Recall")
    # Below ~1e-2 FA/h is the floored/near-zero-recall tail nobody would deploy
    # in (same regime the earlier tau-indexed panel wasted half its height on);
    # cropped from view here, not from the data.
    ax_tradeoff.set_xlim(1e-2, 1e1)
    ax_tradeoff.set_ylim(0.0, 1.02)

    for ax in (ax_recall, ax_tradeoff):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        ax.grid(False, axis="x")

    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT_PDF)  # vector PDF; no dpi needed for vector output
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
    print(f"Figure size: 4.8 x 2.2 in -- include with \\includegraphics[width=\\linewidth]")


if __name__ == "__main__":
    main()

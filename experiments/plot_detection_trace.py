"""
Paper figure: detection trace for one recording, one model (QUANT), one
threshold (tau=0.5) -- signal + confidence map + detections + ground-truth
window, reconstructed entirely from the v2 probability cache (no refitting).

Recording/model selection (reported below, not hand-picked for flattery): scans
every (model=QUANT, fold, window_size, signal) cell in the v2 cache for one with
>=1 true positive AND >=1 false alarm, so the figure shows both outcomes in one
trace. Picked window_size=10s (a middle value, not the most or least favourable)
and a signal with 2 false alarms rather than the minimal 1-FP case, since a
recording with a bit more going on is more representative than the cleanest
possible one.

Run from the repo root:
    PYTHONPATH=src:. python experiments/plot_detection_trace.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from costream.data import load_farseeing_subject_map, get_event_starts
from costream.evaluation import CacheKey, ProbabilityCache
from costream.evaluation.event_detection import get_high_confidence_regions, iou

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "figs/detection_trace.pdf"

# Selected recording -- see module docstring for how/why.
SUBJECT = "96201346"
SIGNAL_INDEX = 6
FOLD = 3
MODEL = "QUANT"
WINDOW_SIZE = 10.0
SEED = 0
TAU = 0.5

FREQ = 100
TOLERANCE = 20.0
DEBOUNCE_SECS = 60.0

QUANT_COLOR = "#eda100"  # same hex as the operating-curve figure
SIGNAL_COLOR = "#999999"


def main():
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    subject_map = load_farseeing_subject_map(ROOT / "data/farseeing.feather")
    df = subject_map[SUBJECT][SIGNAL_INDEX]
    signal_id = f"{SUBJECT}_{SIGNAL_INDEX}"

    cache = ProbabilityCache(ROOT / "results/prob_cache")
    key = CacheKey(model=MODEL, fold=FOLD, window_size=WINDOW_SIZE, seed=SEED, signal_id=signal_id)
    entry = cache.get(key)
    assert entry is not None, f"No cache entry for {key}"

    conf_map = entry.confidence_map()
    mag = df["mag"].to_numpy()
    ts_len = entry.ts_len
    assert len(mag) == ts_len == len(conf_map)

    event_starts = get_event_starts(df["label"].to_numpy())
    assert not isinstance(event_starts, int) and len(event_starts) == 1, (
        "Expected exactly one annotated impact -- FARSEEING is one fall per recording"
    )
    f = int(event_starts[0])

    window_samples = int(WINDOW_SIZE * FREQ)
    tol_samples = int(TOLERANCE * FREQ)
    gt_range = range(f - FREQ, f + tol_samples)

    alarms = get_high_confidence_regions(conf_map, threshold=TAU, min_interval_secs=DEBOUNCE_SECS, freq=FREQ)
    assert alarms is not None and len(alarms) > 0

    detections = []
    for a in alarms:
        detection_range = range(int(a), int(a) + window_samples)
        is_tp = iou(detection_range, gt_range) > 0
        detections.append((int(a), (int(a) - f) / FREQ, is_tp))

    print(f"Selected recording: signal_id={signal_id}  model={MODEL}  fold={FOLD}  "
          f"window_size={WINDOW_SIZE}s  tau={TAU}")
    print(f"Recording length: {ts_len} samples = {ts_len / FREQ:.2f} s "
          f"({ts_len / FREQ / 60:.2f} min)")
    print(f"Impact index f = {f} samples = {f / FREQ:.2f} s")
    print(f"Ground-truth window R = [f-1, f+{TOLERANCE:.0f}) = "
          f"[{(f - FREQ) / FREQ:.2f}, {(f + tol_samples) / FREQ:.2f}) s")
    print(f"Emitted detections ({len(detections)}):")
    for a, offset, is_tp in detections:
        print(f"  t={a / FREQ:.2f}s  offset from f = {offset:+.2f}s  "
              f"{'TRUE POSITIVE' if is_tp else 'FALSE ALARM'}")

    # --- Figure ---
    plt.rcParams.update({
        "font.size": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    t = np.arange(ts_len) / FREQ

    fig, ax_sig = plt.subplots(figsize=(4.8, 1.8))
    ax_conf = ax_sig.twinx()

    # Ground-truth window, shaded, drawn first (under everything else)
    ax_sig.axvspan(gt_range.start / FREQ, gt_range.stop / FREQ, color="#bbbbbb",
                   alpha=0.35, zorder=1, label=r"$R=[f{-}1,f{+}20)$")

    # Raw signal, left axis
    ax_sig.plot(t, mag, color=SIGNAL_COLOR, linewidth=0.6, zorder=2)

    # Confidence map, right axis -- solid line per spec, distinguished from the
    # signal by both color (QUANT hex vs grey) and weight (thick smooth curve
    # vs thin noisy trace), not by dash pattern.
    ax_conf.plot(t, conf_map, color=QUANT_COLOR, linestyle="-", linewidth=1.6,
                 zorder=3, label="$P(t)$ (QUANT)")

    # tau threshold
    ax_conf.axhline(TAU, color="black", linestyle=(0, (2, 2)), linewidth=0.8, zorder=3)
    ax_conf.text(t[-1] * 0.995, TAU + 0.03, r"$\tau=0.5$", ha="right", va="bottom", fontsize=7)

    # Impact
    ax_sig.axvline(f / FREQ, color="black", linewidth=0.9, zorder=4)
    ax_sig.text(f / FREQ + t[-1] * 0.01, ax_sig.get_ylim()[1] * 0.97, "$f$",
                ha="left", va="top", fontsize=7)

    # Detections
    det_t = [a / FREQ for a, _, _ in detections]
    det_y = [conf_map[a] for a, _, _ in detections]
    ax_conf.scatter(det_t, det_y, marker="v", s=26, color="black", zorder=5,
                     label="Detection")

    ax_sig.set_xlabel("Time (s)")
    ax_sig.set_ylabel("Acceleration (g)")
    ax_conf.set_ylabel("Confidence")
    ax_conf.set_ylim(0.0, 1.05)
    ax_sig.set_xlim(0, t[-1])

    ax_sig.spines["top"].set_visible(False)
    ax_conf.spines["top"].set_visible(False)

    # Combined legend, inside the axes, no frame
    handles1, labels1 = ax_sig.get_legend_handles_labels()
    handles2, labels2 = ax_conf.get_legend_handles_labels()
    ax_conf.legend(handles1 + handles2, labels1 + labels2, loc="upper left",
                   frameon=False, fontsize=7, handlelength=1.8, labelspacing=0.3,
                   borderaxespad=0.3)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT_PDF)
    print(f"\nWrote {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
    print("Figure size: 4.8 x 1.8 in -- include with \\includegraphics[width=\\linewidth]")


if __name__ == "__main__":
    main()

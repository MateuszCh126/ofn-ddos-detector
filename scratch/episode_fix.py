"""Empirical test of the derived fix: asymmetric hysteresis (fast alert, slow
clear) so the alarm latches on a real burst and tracks the ongoing DDoS episode
through idle lulls — instead of clearing during every idle-attack step.

Derivation says: per-step inversion is label-driven (idle-attack steps carry no
elevation), NOT a floor-parameter bug. The genuine bursts ARE detectable; the
fix is to make detection episode-aware via clear_windows, plus a low
min_positive_fraction for victim-concentrated (narrow) real attacks.
"""
from __future__ import annotations
import numpy as np

from ddos_ofn.config import BuilderConfig, DetectorConfig
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.metrics import evaluate_predictions
from ddos_ofn.datasets import load_csv_scenario

DATASETS = {
    "1s": r"data\processed\cicddos_udplag.csv",
    "5s": r"data\processed\cicddos_udplag_5s.csv",
}


def evaluate(sim, det_cfg, tag):
    det = DDoSDetector(BuilderConfig(floor_quantile=0.4), det_cfg)
    tr = det.run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else -1
    prec = m.precision if np.isfinite(m.precision) else -1
    f1 = m.f1 if np.isfinite(m.f1) else -1
    print(f"  [{tag:38s}] recall={rec:.3f} prec={prec:.3f} f1={f1:.3f} FPR={m.false_positive_rate:.3f}")
    return f1


def main():
    for label, path in DATASETS.items():
        try:
            sim = load_csv_scenario(path, csv_format="long")
        except Exception as exc:
            print(f"[{label}] skip ({exc})")
            continue
        print(f"\n=== {label} bins  shape={sim.traffic.shape}  attack={(sim.labels==1).sum()}/{len(sim.labels)} ===")
        # Reference: current default.
        evaluate(sim, DetectorConfig(), "DEFAULT")
        # Episode-tracking: fast alert, slow clear, low breadth gate (victim-concentrated).
        for cw in (5, 15, 30, 60):
            cfg = DetectorConfig(
                threshold_mode="absolute",
                alert_threshold=1.0,
                clear_threshold=0.25,
                alert_windows=1,
                clear_windows=cw,
                min_positive_fraction=0.1,
            )
            evaluate(sim, cfg, f"episode: alert=1.0 clear_windows={cw} frac=0.1")


if __name__ == "__main__":
    main()

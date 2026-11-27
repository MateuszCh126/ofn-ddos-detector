"""Validation harness: synthetic suite across router counts + real CSV.

Run: PYTHONPATH=. python scratch/harness.py
Prints per-scenario recall/FPR and a robustness summary so we can compare
configurations (before/after the robustness redesign).
"""
from __future__ import annotations

import numpy as np

from ddos_ofn.config import BuilderConfig, DetectorConfig, SimulationConfig
from ddos_ofn.simulation import generate_scenario
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.metrics import evaluate_predictions
from ddos_ofn.datasets import load_csv_scenario

EXTENDED = ["normal", "ddos_ramp", "ddos_pulse", "ddos_low_and_slow",
            "ddos_rotating", "flash_crowd", "flash_cascade"]
CLEAN = {"normal", "flash_crowd", "flash_cascade"}
REAL_CSV = r"data\processed\cicddos_udplag.csv"


def _run(det, sim):
    tr = det.run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else float("nan")
    return rec, m.false_positive_rate, m.detection_delay, tr


def synthetic(builder=None, detector=None, router_counts=(8, 30, 60, 120)):
    print("=== SYNTHETIC (default-config generalization across router counts) ===")
    worst_recall = 1.0
    worst_fpr = 0.0
    for n in router_counts:
        recalls, fprs = [], []
        for name in EXTENDED:
            sim = generate_scenario(name, SimulationConfig(routers=n))
            det = DDoSDetector(builder or BuilderConfig(), detector or DetectorConfig())
            rec, fpr, delay, _ = _run(det, sim)
            if name in CLEAN:
                fprs.append(fpr)
                worst_fpr = max(worst_fpr, fpr)
            else:
                recalls.append(rec)
                worst_recall = min(worst_recall, rec)
        print(f"  routers={n:4d}  attack recall min/mean={min(recalls):.2f}/{np.mean(recalls):.2f}"
              f"   clean FPR max/mean={max(fprs):.3f}/{np.mean(fprs):.3f}")
    print(f"  >> WORST attack recall={worst_recall:.2f}  WORST clean FPR={worst_fpr:.3f}")
    return worst_recall, worst_fpr


def synthetic_detail(builder=None, detector=None, n=30):
    print(f"=== SYNTHETIC detail (routers={n}) ===")
    for name in EXTENDED:
        sim = generate_scenario(name, SimulationConfig(routers=n))
        det = DDoSDetector(builder or BuilderConfig(), detector or DetectorConfig())
        rec, fpr, delay, tr = _run(det, sim)
        tag = "CLEAN" if name in CLEAN else "ATTACK"
        print(f"  {name:18s}[{tag}] recall={rec:6.3f} FPR={fpr:.3f} delay={delay:4.0f} max={tr.scores.max():.2f}")


def real(builder=None, detector=None):
    print("=== REAL CIC-DDoS2019 UDPLag ===")
    sim = load_csv_scenario(REAL_CSV, csv_format="long")
    det = DDoSDetector(builder or BuilderConfig(), detector or DetectorConfig())
    rec, fpr, delay, tr = _run(det, sim)
    atk = sim.labels == 1
    ben = sim.labels == 0
    print(f"  recall={rec:.4f} FPR={fpr:.4f} delay={delay:.0f} maxscore={tr.scores.max():.3f}")
    print(f"  score benign median={np.median(tr.scores[ben]):.3f} | attack median={np.median(tr.scores[atk]):.3f}"
          f"  (attack should be HIGHER)")
    return rec, fpr


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "syn"):
        synthetic()
    if which in ("all", "detail"):
        synthetic_detail()
    if which in ("all", "real"):
        real()

"""Sweep auto-adaptive knobs (auto_alert_sigma, min_positive_fraction) to pick
robust defaults. The knobs are scale/count-invariant by construction; this just
chooses sensible defaults. Synthetic across router counts + real CSV.

Run in background: PYTHONPATH=. PYTHONIOENCODING=utf-8 python scratch/sweep.py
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
ROUTER_COUNTS = (8, 30, 60, 120)
REAL_CSV = r"data\processed\cicddos_udplag.csv"

SYN = {n: {name: generate_scenario(name, SimulationConfig(routers=n)) for name in EXTENDED}
       for n in ROUTER_COUNTS}
REAL = load_csv_scenario(REAL_CSV, csv_format="long")


def _metrics(det, sim):
    tr = det.run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else float("nan")
    return rec, m.false_positive_rate


def evaluate(sigma, frac):
    det_cfg = DetectorConfig(threshold_mode="auto", auto_alert_sigma=sigma,
                             auto_clear_sigma=sigma * 0.5, min_positive_fraction=frac)
    worst_recall, worst_fpr = 1.0, 0.0
    recalls = []
    for n in ROUTER_COUNTS:
        for name in EXTENDED:
            det = DDoSDetector(BuilderConfig(), det_cfg)
            rec, fpr = _metrics(det, SYN[n][name])
            if name in CLEAN:
                worst_fpr = max(worst_fpr, fpr)
            else:
                worst_recall = min(worst_recall, rec)
                recalls.append(rec)
    det = DDoSDetector(BuilderConfig(), det_cfg)
    real_rec, real_fpr = _metrics(det, REAL)
    return worst_recall, float(np.mean(recalls)), worst_fpr, real_rec, real_fpr


def main():
    sigmas = [1.5, 2.0, 2.5, 3.0]
    fracs = [0.1, 0.2, 0.3, 0.4]
    print(f"{'sigma':>5} {'frac':>5} | {'wRecall':>7} {'mRecall':>7} {'wFPR':>6} | {'realRec':>7} {'realFPR':>7}")
    best = None
    for sigma in sigmas:
        for frac in fracs:
            wr, mr, wf, rr, rf = evaluate(sigma, frac)
            flag = ""
            if wf <= 0.05 and wr >= 0.85:
                flag = " <== PASS"
                if best is None or wr > best[2]:
                    best = (sigma, frac, wr, mr, wf, rr, rf)
            print(f"{sigma:5.1f} {frac:5.2f} | {wr:7.2f} {mr:7.2f} {wf:6.3f} | {rr:7.3f} {rf:7.3f}{flag}")
    print()
    if best:
        print(f"BEST(PASS): sigma={best[0]} frac={best[1]} worstRecall={best[2]:.2f} worstFPR={best[4]:.3f}")
    else:
        print("No combo meets worstFPR<=0.05 AND worstRecall>=0.85.")


if __name__ == "__main__":
    main()

"""Test whether a strict breadth gate (high level_epsilon + min_positive_fraction)
separates narrow flash crowds (25% routers) from broad attacks (70% routers)."""
from __future__ import annotations
import numpy as np
from ddos_ofn.config import BuilderConfig, DetectorConfig, SimulationConfig
from ddos_ofn.simulation import generate_scenario
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.metrics import evaluate_predictions

ATT = ["ddos_ramp", "ddos_pulse", "ddos_low_and_slow", "ddos_rotating"]


def ev(leps, frac, alert):
    bc = BuilderConfig(floor_quantile=0.4, level_epsilon=leps)
    dc = DetectorConfig(threshold_mode="absolute", alert_threshold=alert,
                        clear_threshold=alert * 0.5, min_positive_fraction=frac)
    recs = {}
    nfpr = 0.0
    ffpr = 0.0
    for n in (8, 30, 60, 120):
        for name in ATT:
            sim = generate_scenario(name, SimulationConfig(routers=n))
            tr = DDoSDetector(bc, dc).run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
            r = evaluate_predictions(tr.labels, tr.predictions).recall
            recs.setdefault(name, []).append(r if np.isfinite(r) else 0.0)
        sim = generate_scenario("normal", SimulationConfig(routers=n))
        tr = DDoSDetector(bc, dc).run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
        nfpr = max(nfpr, evaluate_predictions(tr.labels, tr.predictions).false_positive_rate)
        for name in ("flash_crowd", "flash_cascade"):
            sim = generate_scenario(name, SimulationConfig(routers=n))
            tr = DDoSDetector(bc, dc).run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
            ffpr = max(ffpr, evaluate_predictions(tr.labels, tr.predictions).false_positive_rate)
    rstr = "  ".join(f"{k.replace('ddos_', '')[:5]}={np.mean(v):.2f}" for k, v in recs.items())
    print(f"leps={leps} frac={frac} alert={alert} | {rstr} | normFPR={nfpr:.3f} flashFPR={ffpr:.3f}")


if __name__ == "__main__":
    for leps in (1.5, 2.5):
        for frac in (0.35, 0.45):
            ev(leps, frac, 1.0)

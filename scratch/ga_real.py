"""Tune the detector to the real 5s-binned UDPLag data with the GA and report
the achievable recall/FPR operating point vs the untuned default."""
from __future__ import annotations
import numpy as np

from ddos_ofn.config import BuilderConfig, DetectorConfig, GAConfig
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.metrics import evaluate_predictions
from ddos_ofn.datasets import load_csv_scenario, split_scenario_train_validation
from ddos_ofn.ga_optimize import optimize_detector

CSV = r"data\processed\cicddos_udplag_5s.csv"


def _eval(det_cfg, scenario, weights=None, tag=""):
    det = DDoSDetector(BuilderConfig(), det_cfg, weights=weights)
    tr = det.run(scenario.traffic, scenario.router_ids, scenario.labels, scenario.name, feature_names=scenario.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else -1
    prec = m.precision if np.isfinite(m.precision) else -1
    f1 = m.f1 if np.isfinite(m.f1) else -1
    print(f"[{tag}] recall={rec:.3f} prec={prec:.3f} f1={f1:.3f} FPR={m.false_positive_rate:.3f} delay={m.detection_delay:.0f}")


def main():
    sim = load_csv_scenario(CSV, csv_format="long")
    train, val = split_scenario_train_validation(sim, train_fraction=0.6)
    print(f"train steps={train.traffic.shape[0]} val steps={val.traffic.shape[0]}")

    _eval(DetectorConfig(), val, tag="DEFAULT on val")

    ga = GAConfig(population_size=20, generations=12, seed=13)
    res = optimize_detector([train], BuilderConfig(), DetectorConfig(), ga)
    print(f"GA best_fitness={res.best_fitness:.3f} alert={res.alert_threshold:.2f} clear={res.clear_threshold:.2f}"
          f" min_pos={res.min_positive_routers} aw={res.alert_windows} cw={res.clear_windows}")
    tuned = DetectorConfig(
        alert_threshold=res.alert_threshold,
        clear_threshold=res.clear_threshold,
        alert_windows=res.alert_windows,
        clear_windows=res.clear_windows,
        min_positive_routers=res.min_positive_routers,
        min_positive_fraction=0.0,  # GA decoded an absolute count
    )
    _eval(tuned, val, weights=res.weights, tag="GA-TUNED on val")
    _eval(tuned, train, weights=res.weights, tag="GA-TUNED on train")


if __name__ == "__main__":
    main()

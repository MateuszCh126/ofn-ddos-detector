"""Diagnostic run of the OFN detector on the real CIC-DDoS2019 UDPLag data."""
import json
import numpy as np

from ddos_ofn.datasets import load_csv_scenario
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.config import BuilderConfig, DetectorConfig
from ddos_ofn.metrics import evaluate_predictions

CSV = r"data\processed\cicddos_udplag.csv"

sim = load_csv_scenario(CSV, csv_format="long")
print("shape:", sim.traffic.shape, "routers:", len(sim.router_ids))
print("labels: attack=%d benign=%d" % (int((sim.labels == 1).sum()), int((sim.labels == 0).sum())))

# Raw traffic stats: attack vs benign
atk = sim.labels == 1
ben = sim.labels == 0
vol = sim.traffic.sum(axis=1)  # total packets per step
print("\n-- total volume per step --")
print("benign  mean=%.1f median=%.1f max=%.1f" % (vol[ben].mean(), np.median(vol[ben]), vol[ben].max()))
print("attack  mean=%.1f median=%.1f max=%.1f" % (vol[atk].mean(), np.median(vol[atk]), vol[atk].max()))

def run(cfg_det, weights=None, tag=""):
    det = DDoSDetector(BuilderConfig(), cfg_det, weights=weights)
    tr = det.run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else float("nan")
    prec = m.precision if np.isfinite(m.precision) else float("nan")
    print("\n[%s] recall=%.4f precision=%.4f FPR=%.4f delay=%.0f maxscore=%.3f" % (
        tag, rec, prec, m.false_positive_rate, m.detection_delay, tr.scores.max()))
    s = tr.scores
    print("   score: benign median=%.3f p95=%.3f | attack median=%.3f p95=%.3f max=%.3f" % (
        np.median(s[ben]), np.percentile(s[ben], 95), np.median(s[atk]), np.percentile(s[atk], 95), s[atk].max()))
    return tr

# 1) default config
run(DetectorConfig(), tag="DEFAULT alert=1.5")

# 2) tuned model from artifacts
bp = json.load(open(r"artifacts\best_params.json"))
tuned = DetectorConfig(
    alert_threshold=bp["alert_threshold"],
    clear_threshold=bp["clear_threshold"],
    alert_windows=bp["alert_windows"],
    clear_windows=bp["clear_windows"],
    min_positive_routers=bp["min_positive_routers"],
)
run(tuned, weights=bp["weights"], tag="TUNED  alert=%.2f" % bp["alert_threshold"])

# 3) very low threshold sanity: can it EVER fire on attacks?
run(DetectorConfig(alert_threshold=0.3, clear_threshold=0.1, min_positive_routers=1),
    tag="LOW    alert=0.3 minpos=1")

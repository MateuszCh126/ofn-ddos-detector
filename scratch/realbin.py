"""Does coarser time-binning lift real-data recall? Per-second binning labels
many idle steps as 'attack' (UDPLag flood is bursty); aggregating into wider
bins consolidates each burst with its label. Convert at several bin widths and
evaluate the default detector on each."""
from __future__ import annotations
import numpy as np

from ddos_ofn.cicddos2019 import ConversionConfig, convert_cicddos2019
from ddos_ofn.config import BuilderConfig, DetectorConfig
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.metrics import evaluate_predictions
from ddos_ofn.datasets import load_csv_scenario

RAW = r"data\raw\UDPLag.csv"


def run_for(bin_seconds):
    out = rf"data\processed\cicddos_udplag_{int(bin_seconds)}s.csv"
    rep = convert_cicddos2019(RAW, out, ConversionConfig(
        bin_seconds=float(bin_seconds), router_key="dst_ip", num_routers=8,
        metrics=("flow_count", "packet_count")))
    sim = load_csv_scenario(out, csv_format="long")
    atk = sim.labels == 1
    ben = sim.labels == 0
    det = DDoSDetector(BuilderConfig(), DetectorConfig())
    tr = det.run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else -1
    prec = m.precision if np.isfinite(m.precision) else -1
    print(f"bin={bin_seconds:>4}s steps={sim.traffic.shape[0]:4d} ben/atk={ben.sum()}/{atk.sum()}"
          f" | recall={rec:.3f} prec={prec:.3f} FPR={m.false_positive_rate:.3f} delay={m.detection_delay:.0f}"
          f" | score ben={np.median(tr.scores[ben]):.2f} atk={np.median(tr.scores[atk]):.2f}")


if __name__ == "__main__":
    for b in (5, 10, 30):
        run_for(b)

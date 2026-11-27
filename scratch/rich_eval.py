"""Convert UDPLag with rich CICFlowMeter features and evaluate whether they
improve benign/attack separation over volume-only."""
from __future__ import annotations
import numpy as np

from ddos_ofn.cicddos2019 import ConversionConfig, convert_cicddos2019
from ddos_ofn.config import BuilderConfig, DetectorConfig
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.metrics import evaluate_predictions
from ddos_ofn.datasets import load_csv_scenario
from ddos_ofn.baseline import robust_floor_scale

RAW = r"data\raw\UDPLag.csv"
OUT = r"data\processed\cicddos_udplag_rich_5s.csv"
FEATURES = ("packet_count", "flow_count", "syn_count", "src_ip_entropy", "src_port_entropy")


def feature_separation(sim):
    """For each feature: median per-step network mean during benign vs attack,
    in robust-sigma units (how the detector actually sees it)."""
    atk = sim.labels == 1
    ben = sim.labels == 0
    print("\n-- per-feature separation (network-mean, robust-sigma above floor) --")
    for fi, name in enumerate(sim.feature_names):
        feat = sim.traffic[:, :, fi]  # (steps, routers)
        # normalize each router by its own global floor, then average across routers
        z = np.zeros_like(feat)
        for r in range(feat.shape[1]):
            c, s = robust_floor_scale(feat[:, r], floor_quantile=0.4, min_scale=1.0)
            z[:, r] = np.clip((feat[:, r] - c) / s, 0, 8)
        net = z.mean(axis=1)
        print(f"  {name:18s} benign med={np.median(net[ben]):.3f}  attack med={np.median(net[atk]):.3f}"
              f"  (attack higher = informative)")


def run(sim, weights, tag):
    det = DDoSDetector(BuilderConfig(), DetectorConfig(), feature_weights=weights)
    tr = det.run(sim.traffic, sim.router_ids, sim.labels, sim.name, feature_names=sim.feature_names)
    m = evaluate_predictions(tr.labels, tr.predictions)
    rec = m.recall if np.isfinite(m.recall) else -1
    prec = m.precision if np.isfinite(m.precision) else -1
    f1 = m.f1 if np.isfinite(m.f1) else -1
    print(f"[{tag}] recall={rec:.3f} prec={prec:.3f} f1={f1:.3f} FPR={m.false_positive_rate:.3f}")


def main():
    rep = convert_cicddos2019(RAW, OUT, ConversionConfig(
        bin_seconds=5.0, router_key="dst_ip", num_routers=8, metrics=FEATURES))
    print(f"converted: steps={rep.steps} routers={len(rep.routers)} ben/atk={rep.benign_steps}/{rep.attack_steps}")
    sim = load_csv_scenario(OUT, csv_format="long")
    print("features:", sim.feature_names, "shape:", sim.traffic.shape)

    feature_separation(sim)

    print()
    run(sim, None, "all features equal")
    run(sim, {"packet_count": 1.0, "flow_count": 1.0, "syn_count": 0, "src_ip_entropy": 0, "src_port_entropy": 0}, "volume only (pkt+flow)")
    run(sim, {"packet_count": 0, "flow_count": 1.0, "syn_count": 1.0, "src_ip_entropy": 1.0, "src_port_entropy": 1.0}, "flow+syn+entropy")


if __name__ == "__main__":
    main()

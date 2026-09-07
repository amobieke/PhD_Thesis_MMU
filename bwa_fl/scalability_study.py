"""
Scalability Study: Network lifetime improvement vs N ∈ {20, 50, 100}

Compares BWA-FL, FedAvg, FedProx, FedAvg+TopK, and SusFL.
Writes results/scalability.json for use by figures.py.

Usage:  python scalability_study.py
"""

import json
import os

import numpy as np

from config import CFG
from datasets import load_har, partition_dirichlet, build_reference_dataset
from main import simulate, half_life
from strategy import (
    BWAFLStrategy,
    FedAvgLifetime,
    FedProxStrategy,
    FedAvgTopKStrategy,
    SusFlSelectionStrategy,
)

NODE_COUNTS = [20, 50, 100]

STRATEGIES = {
    "bwa_fl":      lambda **kw: BWAFLStrategy(**kw),
    "fedavg":      lambda **kw: FedAvgLifetime(**kw),
    "fedprox":     lambda **kw: FedProxStrategy(**kw),
    "fedavg_topk": lambda **kw: FedAvgTopKStrategy(**kw),
    "susfl":       lambda **kw: SusFlSelectionStrategy(**kw),
}

LABELS = {
    "bwa_fl":      "BWA-FL",
    "fedavg":      "FedAvg",
    "fedprox":     "FedProx",
    "fedavg_topk": "FedAvg+Top-K",
    "susfl":       "SusFL",
}


def run_scalability() -> None:
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    X_train, y_train, X_test, y_test = load_har(CFG.DATA_DIR)
    results: dict = {}

    for N in NODE_COUNTS:
        print(f"\n{'='*50}\n  N = {N} nodes\n{'='*50}")
        strat_lifes = {k: [] for k in STRATEGIES}

        for seed in range(CFG.NUM_SEEDS):
            partitions = partition_dirichlet(
                X_train, y_train, N, CFG.DIRICHLET_ALPHA, seed
            )
            X_ref, y_ref = build_reference_dataset(
                X_train, y_train, CFG.REF_SAMPLES_PER_CLASS, seed
            )
            common = dict(
                num_clients=N, seed=seed,
                fraction_fit=1.0, fraction_evaluate=0.0,
                min_fit_clients=1, min_available_clients=1,
            )

            for key, factory in STRATEGIES.items():
                strat = factory(**common)
                simulate(
                    f"{LABELS[key]} N={N} seed={seed}", strat,
                    partitions, X_ref, y_ref, X_test, y_test, "HAR", CFG.NUM_ROUNDS,
                )
                life = half_life(strat.log["alive"], total=N)
                strat_lifes[key].append(life)
                print(f"  seed={seed}  {LABELS[key]:15s} lifetime={life}r")

        results[str(N)] = {
            key: {
                "mean": float(np.mean(strat_lifes[key])),
                "std":  float(np.std(strat_lifes[key])),
            }
            for key in STRATEGIES
        }

    out = os.path.join(CFG.RESULTS_DIR, "scalability.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nScalability saved → {out}")
    for n, s in results.items():
        bwa = s["bwa_fl"]["mean"]
        fedavg = s["fedavg"]["mean"]
        gain = (bwa / max(fedavg, 1) - 1.0) * 100
        print(f"  N={n}  BWA-FL={bwa:.1f}r  FedAvg={fedavg:.1f}r  gain=+{gain:.1f}%")
        for key in ["fedprox", "fedavg_topk", "susfl"]:
            print(f"        {LABELS[key]:15s} = {s[key]['mean']:.1f}r")


if __name__ == "__main__":
    run_scalability()

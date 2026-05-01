"""
Scalability Study: Network lifetime improvement vs number of nodes N ∈ {20, 50, 100}

Writes results/scalability.json for use by figures.py.

Usage:  python scalability_study.py
"""

import json
import os

import numpy as np
import flwr as fl

from config import CFG
from datasets import load_har, partition_dirichlet, build_reference_dataset
from main import make_client_fn, make_evaluate_fn, half_life
from strategy import BWAFLStrategy, FedAvgLifetime

NODE_COUNTS = [20, 50, 100]


def run_scalability() -> None:
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    X_train, y_train, X_test, y_test = load_har(CFG.DATA_DIR)
    results: dict = {}

    for N in NODE_COUNTS:
        print(f"\n{'='*50}\n  N = {N} nodes\n{'='*50}")
        bwa_lifes, fedavg_lifes = [], []

        for seed in range(CFG.NUM_SEEDS):
            partitions = partition_dirichlet(
                X_train, y_train, N, CFG.DIRICHLET_ALPHA, seed
            )
            X_ref, y_ref = build_reference_dataset(
                X_train, y_train, CFG.REF_SAMPLES_PER_CLASS, seed
            )
            evaluate_fn = make_evaluate_fn(X_test, y_test, "HAR")
            client_fn   = make_client_fn(partitions, X_ref, y_ref, "HAR")

            common = dict(
                fraction_fit=1.0, fraction_evaluate=0.0,
                min_fit_clients=1, min_available_clients=1,
            )

            # BWA-FL
            bwa = BWAFLStrategy(num_clients=N, seed=seed, **common)
            bwa.evaluate_fn = evaluate_fn
            bwa.fit_metrics_aggregation_fn = lambda m: {}
            bwa.evaluate_metrics_aggregation_fn = (
                lambda m: {"accuracy": np.mean([v["accuracy"] for _, v in m])} if m else {}
            )
            fl.simulation.start_simulation(
                client_fn=client_fn, num_clients=N,
                config=fl.server.ServerConfig(num_rounds=CFG.NUM_ROUNDS),
                strategy=bwa,
                client_resources={"num_cpus": 1, "num_gpus": 0.0},
            )
            bwa_life = half_life(bwa.log["alive"], total=N)
            bwa_lifes.append(bwa_life)

            # FedAvg
            fedavg = FedAvgLifetime(num_clients=N, seed=seed, **common)
            fedavg.evaluate_fn = evaluate_fn
            fedavg.fit_metrics_aggregation_fn = lambda m: {}
            fedavg.evaluate_metrics_aggregation_fn = (
                lambda m: {"accuracy": np.mean([v["accuracy"] for _, v in m])} if m else {}
            )
            fl.simulation.start_simulation(
                client_fn=client_fn, num_clients=N,
                config=fl.server.ServerConfig(num_rounds=CFG.NUM_ROUNDS),
                strategy=fedavg,
                client_resources={"num_cpus": 1, "num_gpus": 0.0},
            )
            fedavg_life = half_life(fedavg.log["alive"], total=N)
            fedavg_lifes.append(fedavg_life)

            pct = (bwa_life / max(fedavg_life, 1) - 1.0) * 100
            print(f"  seed={seed}  BWA-FL={bwa_life}r  FedAvg={fedavg_life}r  gain=+{pct:.1f}%")

        results[str(N)] = {
            "bwa_fl":       float(np.mean(bwa_lifes)),
            "bwa_fl_std":   float(np.std(bwa_lifes)),
            "fedavg":       float(np.mean(fedavg_lifes)),
            "fedavg_std":   float(np.std(fedavg_lifes)),
        }

    out = os.path.join(CFG.RESULTS_DIR, "scalability.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nScalability saved → {out}")
    for n, stats in results.items():
        gain = (stats["bwa_fl"] / max(stats["fedavg"], 1) - 1.0) * 100
        print(f"  N={n}  BWA-FL={stats['bwa_fl']:.1f}r  FedAvg={stats['fedavg']:.1f}r  gain=+{gain:.1f}%")


if __name__ == "__main__":
    run_scalability()

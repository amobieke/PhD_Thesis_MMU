"""
Ablation Study: Compression Threshold θ

Runs BWA-FL with θ ∈ {0.2, 0.3, 0.4, 0.5} across NUM_SEEDS seeds.
Writes results/ablation_theta.json for use by figures.py.

Usage:  python ablation_study.py
"""

import json
import os

import numpy as np
import flwr as fl

from config import CFG
from datasets import load_har, partition_dirichlet, build_reference_dataset
from main import make_client_fn, make_evaluate_fn, half_life
from strategy import BWAFLStrategy

THETAS = [0.2, 0.3, 0.4, 0.5]


def run_ablation() -> None:
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    X_train, y_train, X_test, y_test = load_har(CFG.DATA_DIR)
    results: dict = {}

    for theta in THETAS:
        print(f"\n{'='*50}\n  θ = {theta}\n{'='*50}")
        accs, lifetimes = [], []

        for seed in range(CFG.NUM_SEEDS):
            partitions = partition_dirichlet(
                X_train, y_train, CFG.NUM_CLIENTS, CFG.DIRICHLET_ALPHA, seed
            )
            X_ref, y_ref = build_reference_dataset(
                X_train, y_train, CFG.REF_SAMPLES_PER_CLASS, seed
            )
            evaluate_fn = make_evaluate_fn(X_test, y_test, "HAR")
            client_fn   = make_client_fn(partitions, X_ref, y_ref, "HAR")

            strategy = BWAFLStrategy(
                compression_threshold=theta,
                seed=seed,
                fraction_fit=1.0,
                fraction_evaluate=0.0,
                min_fit_clients=1,
                min_available_clients=1,
            )
            strategy.evaluate_fn = evaluate_fn
            strategy.fit_metrics_aggregation_fn = lambda m: {}
            strategy.evaluate_metrics_aggregation_fn = (
                lambda m: {"accuracy": np.mean([v["accuracy"] for _, v in m])} if m else {}
            )

            history = fl.simulation.start_simulation(
                client_fn=client_fn,
                num_clients=CFG.NUM_CLIENTS,
                config=fl.server.ServerConfig(num_rounds=CFG.NUM_ROUNDS),
                strategy=strategy,
                client_resources={"num_cpus": 1, "num_gpus": 0.0},
            )

            acc_seq = [v for _, v in history.metrics_centralized.get("accuracy", [])]
            final_acc = acc_seq[-1] if acc_seq else 0.0
            lifetime  = half_life(strategy.log["alive"])

            accs.append(final_acc)
            lifetimes.append(lifetime)
            print(f"  seed={seed}  acc={final_acc*100:.2f}%  lifetime={lifetime} rds")

        results[str(theta)] = {
            "accuracy":      float(np.mean(accs)),
            "accuracy_std":  float(np.std(accs)),
            "lifetime":      float(np.mean(lifetimes)),
            "lifetime_std":  float(np.std(lifetimes)),
        }

    out = os.path.join(CFG.RESULTS_DIR, "ablation_theta.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAblation saved → {out}")
    for theta, stats in results.items():
        print(
            f"  θ={theta}  acc={stats['accuracy']*100:.2f}±{stats['accuracy_std']*100:.2f}%"
            f"  lifetime={stats['lifetime']:.1f}±{stats['lifetime_std']:.1f} rds"
        )


if __name__ == "__main__":
    run_ablation()

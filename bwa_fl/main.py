"""
BWA-FL main experiment runner.

Usage
-----
    python main.py                     # HAR, 3 seeds
    python main.py --dataset FEMNIST   # FEMNIST, 3 seeds
    python main.py --seeds 1           # single seed (faster debugging)

Output
------
  results/results_seed{k}.json   — per-seed raw history
  results/summary.json            — mean ± std across seeds (feeds figures.py)
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import flwr as fl
from flwr.common import parameters_to_ndarrays

from config import CFG
from datasets import (
    build_reference_dataset,
    load_har,
    load_femnist,
    make_dataloader,
    partition_dirichlet,
    partition_femnist_dirichlet,
)
from client import BWAFLClient, evaluate_model
from models import get_model
from strategy import (
    BWAFLStrategy,
    FedAvgLifetime,
    FedProxStrategy,
    FedAvgTopKStrategy,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_har(seed: int):
    X_train, y_train, X_test, y_test = load_har(CFG.DATA_DIR)
    partitions = partition_dirichlet(
        X_train, y_train, CFG.NUM_CLIENTS, CFG.DIRICHLET_ALPHA, seed
    )
    X_ref, y_ref = build_reference_dataset(
        X_train, y_train, CFG.REF_SAMPLES_PER_CLASS, seed
    )
    return partitions, (X_test, y_test), (X_ref, y_ref)


def prepare_femnist(seed: int):
    train_ds, test_ds = load_femnist(CFG.DATA_DIR)
    client_idx = partition_femnist_dirichlet(
        train_ds, CFG.NUM_CLIENTS, CFG.DIRICHLET_ALPHA, seed
    )
    return client_idx, test_ds, None


# ── Global evaluation ─────────────────────────────────────────────────────────

def make_evaluate_fn(X_test: np.ndarray, y_test: np.ndarray, dataset: str):
    def _fn(server_round: int, parameters, config):
        model = get_model(dataset).to(DEVICE)
        arrays = parameters_to_ndarrays(parameters)
        for param, arr in zip(model.parameters(), arrays):
            param.data = torch.tensor(arr, dtype=torch.float32).to(DEVICE)
        loader = make_dataloader(X_test, y_test, 256, shuffle=False)
        loss, acc = evaluate_model(model, loader, DEVICE)
        return float(loss), {"accuracy": float(acc)}

    return _fn


# ── Client factory ────────────────────────────────────────────────────────────

def make_client_fn(
    partitions: List[Tuple[np.ndarray, np.ndarray]],
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    dataset: str,
):
    def _fn(cid: str) -> BWAFLClient:
        X_c, y_c = partitions[int(cid)]
        return BWAFLClient(cid, X_c, y_c, X_ref, y_ref, dataset)

    return _fn


# ── Single experiment ─────────────────────────────────────────────────────────

def run(name: str, strategy, client_fn, evaluate_fn, num_rounds: int):
    print(f"\n{'='*60}\n  {name}\n{'='*60}")
    strategy.evaluate_fn = evaluate_fn
    strategy.fit_metrics_aggregation_fn = lambda m: {}
    strategy.evaluate_metrics_aggregation_fn = (
        lambda m: {"accuracy": np.mean([v["accuracy"] for _, v in m])}
        if m else {}
    )
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=CFG.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )
    return history


# ── Lifetime helper ───────────────────────────────────────────────────────────

def half_life(alive_seq: List[int], total: int = CFG.NUM_CLIENTS) -> int:
    """Round at which alive nodes first drop to ≤ 50% of total."""
    half = total // 2
    for r, a in enumerate(alive_seq):
        if a <= half:
            return r + 1
    return len(alive_seq)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(dataset: str, num_seeds: int):
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    all_results: Dict[str, dict] = {}

    for seed in range(num_seeds):
        print(f"\n{'#'*60}\n  SEED {seed + 1}/{num_seeds}  |  dataset={dataset}\n{'#'*60}")

        # Prepare data
        partitions, (X_test, y_test), (X_ref, y_ref) = prepare_har(seed) \
            if dataset == "HAR" else prepare_femnist(seed)

        evaluate_fn = make_evaluate_fn(X_test, y_test, dataset)
        client_fn = make_client_fn(partitions, X_ref, y_ref, dataset)

        common = dict(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=1,
            min_available_clients=1,
        )
        seed_result: Dict[str, dict] = {}

        # ── BWA-FL ────────────────────────────────────────────────────────
        bwa = BWAFLStrategy(seed=seed, **common)
        h = run("BWA-FL", bwa, client_fn, evaluate_fn, CFG.NUM_ROUNDS)
        seed_result["bwa_fl"] = {
            "accuracy_history": [v for _, v in h.metrics_centralized.get("accuracy", [])],
            "alive_history":    bwa.log["alive"],
            "comm_kb_history":  bwa.log["comm_kb"],
        }

        # ── FedAvg ────────────────────────────────────────────────────────
        fedavg = FedAvgLifetime(seed=seed, **common)
        h = run("FedAvg", fedavg, client_fn, evaluate_fn, CFG.NUM_ROUNDS)
        seed_result["fedavg"] = {
            "accuracy_history": [v for _, v in h.metrics_centralized.get("accuracy", [])],
            "alive_history":    fedavg.log["alive"],
            "comm_kb_history":  fedavg.log["comm_kb"],
        }

        # ── FedProx ───────────────────────────────────────────────────────
        fedprox = FedProxStrategy(mu=0.01, seed=seed, **common)
        h = run("FedProx (μ=0.01)", fedprox, client_fn, evaluate_fn, CFG.NUM_ROUNDS)
        seed_result["fedprox"] = {
            "accuracy_history": [v for _, v in h.metrics_centralized.get("accuracy", [])],
            "alive_history":    fedprox.log["alive"],
            "comm_kb_history":  fedprox.log["comm_kb"],
        }

        # ── FedAvg + Top-K (ρ=0.5) ────────────────────────────────────────
        topk = FedAvgTopKStrategy(fixed_ratio=0.5, seed=seed, **common)
        h = run("FedAvg+Top-K (ρ=0.5)", topk, client_fn, evaluate_fn, CFG.NUM_ROUNDS)
        seed_result["fedavg_topk"] = {
            "accuracy_history": [v for _, v in h.metrics_centralized.get("accuracy", [])],
            "alive_history":    topk.log["alive"],
            "comm_kb_history":  topk.log["comm_kb"],
        }

        all_results[f"seed_{seed}"] = seed_result
        out = os.path.join(CFG.RESULTS_DIR, f"results_seed{seed}.json")
        with open(out, "w") as f:
            json.dump(seed_result, f, indent=2)
        print(f"Saved: {out}")

    # ── Aggregate and print summary ───────────────────────────────────────────
    summary = _aggregate(all_results)
    summary_path = os.path.join(CFG.RESULTS_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary → {summary_path}")
    _print_table(summary)


def _aggregate(all_results: dict) -> dict:
    methods = list(next(iter(all_results.values())).keys())
    summary: Dict[str, dict] = {}

    for method in methods:
        acc_all, alive_all, comm_all = [], [], []
        for seed_data in all_results.values():
            acc_all.append(seed_data[method]["accuracy_history"])
            alive_all.append(seed_data[method]["alive_history"])
            comm_all.append(seed_data[method]["comm_kb_history"])

        acc_arr   = np.array(acc_all)
        alive_arr = np.array(alive_all)
        comm_arr  = np.array(comm_all)

        lifetimes = [half_life(seq) for seq in alive_all]

        summary[method] = {
            "final_accuracy_mean":   float(acc_arr[:, -1].mean()),
            "final_accuracy_std":    float(acc_arr[:, -1].std()),
            "network_lifetime_mean": float(np.mean(lifetimes)),
            "network_lifetime_std":  float(np.std(lifetimes)),
            "avg_comm_kb_mean":      float(comm_arr.mean()),
            "avg_comm_kb_std":       float(comm_arr.mean(axis=1).std()),
            "accuracy_history_mean": acc_arr.mean(axis=0).tolist(),
            "accuracy_history_std":  acc_arr.std(axis=0).tolist(),
            "alive_history_mean":    alive_arr.mean(axis=0).tolist(),
            "alive_history_std":     alive_arr.std(axis=0).tolist(),
            "comm_kb_history_mean":  comm_arr.mean(axis=0).tolist(),
        }

    return summary


def _print_table(summary: dict) -> None:
    print("\n" + "=" * 72)
    print(f"{'Method':<22} {'Accuracy (%)':>14} {'Lifetime (rnd)':>16} {'Comm KB/r':>10}")
    print("-" * 72)
    labels = {
        "bwa_fl":      "BWA-FL (Ours)",
        "fedavg":      "FedAvg",
        "fedprox":     "FedProx",
        "fedavg_topk": "FedAvg+Top-K",
    }
    for method, stats in summary.items():
        acc  = f"{stats['final_accuracy_mean']*100:.1f} ± {stats['final_accuracy_std']*100:.1f}"
        life = f"{stats['network_lifetime_mean']:.0f} ± {stats['network_lifetime_std']:.0f}"
        comm = f"{stats['avg_comm_kb_mean']:.0f}"
        name = labels.get(method, method)
        print(f"{name:<22} {acc:>14} {life:>16} {comm:>10}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HAR", choices=["HAR", "FEMNIST"])
    parser.add_argument("--seeds", type=int, default=CFG.NUM_SEEDS)
    args = parser.parse_args()
    main(dataset=args.dataset, num_seeds=args.seeds)

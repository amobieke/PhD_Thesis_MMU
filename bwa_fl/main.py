"""
BWA-FL main experiment runner — direct FL simulation (no Ray required).

Usage
-----
    python main.py                     # HAR, 3 seeds
    python main.py --dataset ENERGY    # European energy experiment, 3 seeds
    python main.py --seeds 1           # single seed (quick test)

Output
------
  results/results_seed{k}.json
  results/summary.json                 <- fed into figures.py
"""

import argparse
import json
import os
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import CFG
from datasets import (
    build_reference_dataset,
    load_har,
    load_ember_europe,
    partition_energy,
    make_dataloader,
    make_regression_dataloader,
    partition_dirichlet,
)
from client import BWAFLClient, evaluate_model
from models import get_model
from strategy import (
    BWAFLStrategy,
    FedAvgLifetime,
    FedProxStrategy,
    FedAvgTopKStrategy,
    SusFlSelectionStrategy,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))

_ENERGY_NORM: Dict[str, float] = {}   # populated once by prepare_energy; used in evaluate_global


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



def prepare_energy(seed: int):
    """
    Partition European electricity price data per country (FL client).

    Returns
    -------
    partitions   : list of (X_train, y_train) per country, indexed same as ENERGY_COUNTRIES
    pooled_test  : (X_test, y_test) concatenated across all countries
    val_parts    : dict {country -> (X_val, y_val)} used as reference/quality set
    country_ids  : list of country code strings (used as cids)
    """
    global _ENERGY_NORM
    prices, g_mean, g_std = load_ember_europe(
        CFG.DATA_DIR, CFG.ENERGY_COUNTRIES, seed=seed
    )
    _ENERGY_NORM = {"mean": g_mean, "std": g_std}

    train_parts, val_parts, pooled_test = partition_energy(
        prices,
        lookback=CFG.ENERGY_LOOKBACK,
        horizon=CFG.ENERGY_HORIZON,
        mean=g_mean,
        std=g_std,
    )
    country_ids = CFG.ENERGY_COUNTRIES
    partitions = [train_parts[c] for c in country_ids]

    # Use each country's own val set as its reference (quality estimation)
    return partitions, pooled_test, val_parts, country_ids


# ── Global evaluation ─────────────────────────────────────────────────────────

def evaluate_global(
    params: List[np.ndarray], X_test: np.ndarray, y_test: np.ndarray, dataset: str
) -> Tuple[float, float]:
    """Return (loss, metric) where metric = accuracy for classification, MAE for regression."""
    model = get_model(dataset).to(DEVICE)
    for p, arr in zip(model.parameters(), params):
        p.data = torch.tensor(arr, dtype=torch.float32).to(DEVICE)
    reg = (dataset == "ENERGY")
    if reg:
        loader = make_regression_dataloader(X_test, y_test, 256, shuffle=False)
    else:
        loader = make_dataloader(X_test, y_test, 256, shuffle=False)
    return evaluate_model(model, loader, DEVICE, regression=reg)


# ── Network lifetime ──────────────────────────────────────────────────────────

def half_life(alive_seq: List[int], total: int = CFG.NUM_CLIENTS) -> int:
    half = total // 2
    for r, a in enumerate(alive_seq):
        if a <= half:
            return r + 1
    return len(alive_seq)


# ── Direct FL simulation loop (no Ray / Flower server required) ───────────────

def simulate(
    name: str,
    strategy,
    partitions: List[Tuple[np.ndarray, np.ndarray]],
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset: str,
    num_rounds: int,
) -> Dict:
    """
    Run a federated learning simulation using direct function calls.
    Bypasses Flower's simulation engine so Ray is not required.
    All BWA-FL strategy logic (compression, weighting, battery decay) is used
    unchanged — only the Flower server infrastructure is skipped.
    """
    print(f"\n{'='*60}\n  {name}\n{'='*60}")

    # Initialise global model parameters
    init_model = get_model(dataset)
    global_params: List[np.ndarray] = [p.detach().cpu().numpy() for p in init_model.parameters()]

    accuracy_history: List[float] = []

    for rnd in range(1, num_rounds + 1):
        fit_results = []

        for cid_int, (X_c, y_c) in enumerate(partitions):
            cid = str(cid_int)

            # Skip dead nodes (BWA-FL tracks this in strategy.dead)
            if hasattr(strategy, "dead") and cid in strategy.dead:
                continue

            # Determine compression ratio
            ratio = 1.0
            if hasattr(strategy, "_ratio") and hasattr(strategy, "_get_battery"):
                ratio = strategy._ratio(strategy._get_battery(cid))
            cfg = {"round": rnd, "cid": cid, "compression_ratio": ratio}

            # Local training
            client = BWAFLClient(cid, X_c, y_c, X_ref, y_ref, dataset)
            updated_params, num_examples, metrics = client.fit(global_params, cfg)

            # Wrap in lightweight proxy/result objects the strategy expects
            proxy = SimpleNamespace(cid=cid)
            fit_res = SimpleNamespace(
                parameters=ndarrays_to_parameters(updated_params),
                num_examples=num_examples,
                metrics=metrics,
                status=None,
            )
            fit_results.append((proxy, fit_res))

        if not fit_results:
            print(f"  Round {rnd:3d}: no active clients left — stopping.")
            break

        # Aggregation (full BWA-FL / FedAvg / etc. logic runs here)
        new_params_fl, agg_metrics = strategy.aggregate_fit(rnd, fit_results, [])
        if new_params_fl is not None:
            global_params = parameters_to_ndarrays(new_params_fl)

        # Global evaluation
        _, acc = evaluate_global(global_params, X_test, y_test, dataset)
        accuracy_history.append(float(acc))

        alive = strategy.log["alive"][-1] if strategy.log.get("alive") else CFG.NUM_CLIENTS
        comm  = strategy.log["comm_kb"][-1] if strategy.log.get("comm_kb") else 0.0
        print(
            f"  Round {rnd:3d}/{num_rounds} | acc={acc*100:.2f}%"
            f" | alive={alive}/{CFG.NUM_CLIENTS} | comm={comm:.0f} KB"
        )

    return {
        "accuracy_history": accuracy_history,
        "alive_history":   strategy.log.get("alive", []),
        "comm_kb_history": strategy.log.get("comm_kb", []),
        "ec_history":      strategy.log.get("ec", []),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(dataset: str, num_seeds: int) -> None:
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    all_results: Dict[str, dict] = {}

    if dataset == "ENERGY":
        _run_energy_experiment(num_seeds)
        return

    for seed in range(num_seeds):
        print(f"\n{'#'*60}\n  SEED {seed+1}/{num_seeds}  |  dataset={dataset}\n{'#'*60}")

        partitions, (X_test, y_test), (X_ref, y_ref) = prepare_har(seed)

        common = dict(
            num_clients=CFG.NUM_CLIENTS,
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=1,
            min_available_clients=1,
            seed=seed,
        )
        seed_result: Dict[str, dict] = {}

        # ── BWA-FL ────────────────────────────────────────────────────────
        seed_result["bwa_fl"] = simulate(
            "BWA-FL",
            BWAFLStrategy(**common),
            partitions, X_ref, y_ref, X_test, y_test, dataset, CFG.NUM_ROUNDS,
        )

        # ── FedAvg ────────────────────────────────────────────────────────
        seed_result["fedavg"] = simulate(
            "FedAvg",
            FedAvgLifetime(**common),
            partitions, X_ref, y_ref, X_test, y_test, dataset, CFG.NUM_ROUNDS,
        )

        # ── FedProx ───────────────────────────────────────────────────────
        seed_result["fedprox"] = simulate(
            "FedProx (mu=0.01)",
            FedProxStrategy(mu=0.01, **common),
            partitions, X_ref, y_ref, X_test, y_test, dataset, CFG.NUM_ROUNDS,
        )

        # ── FedAvg + Top-K (r=0.5) ────────────────────────────────────────
        seed_result["fedavg_topk"] = simulate(
            "FedAvg + Top-K (r=0.5)",
            FedAvgTopKStrategy(fixed_ratio=0.5, **common),
            partitions, X_ref, y_ref, X_test, y_test, dataset, CFG.NUM_ROUNDS,
        )

        # ── SusFL (energy-threshold selection) ───────────────────────────
        seed_result["susfl"] = simulate(
            "SusFL (threshold=0.3)",
            SusFlSelectionStrategy(
                energy_threshold=CFG.COMPRESSION_THRESHOLD, **common
            ),
            partitions, X_ref, y_ref, X_test, y_test, dataset, CFG.NUM_ROUNDS,
        )

        all_results[f"seed_{seed}"] = seed_result
        tag = dataset.lower()
        out = os.path.join(CFG.RESULTS_DIR, f"results_{tag}_seed{seed}.json")
        with open(out, "w") as f:
            json.dump(seed_result, f, indent=2)
        print(f"\nSeed {seed} saved → {out}")

    summary = _aggregate(all_results)
    tag = dataset.lower()
    summary_path = os.path.join(CFG.RESULTS_DIR, f"summary_{tag}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary → {summary_path}")
    _print_table(summary)


# ── Energy market experiment ──────────────────────────────────────────────────

def _simulate_energy(
    name: str,
    strategy,
    partitions: List[Tuple[np.ndarray, np.ndarray]],
    val_parts: Dict[str, Tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    country_ids: List[str],
    num_rounds: int,
) -> Dict:
    """Energy-aware simulation: country codes as cids, MAE as accuracy metric."""
    print(f"\n{'='*60}\n  {name}\n{'='*60}")

    init_model = get_model("ENERGY")
    global_params: List[np.ndarray] = [p.detach().cpu().numpy() for p in init_model.parameters()]

    mae_history: List[float] = []

    for rnd in range(1, num_rounds + 1):
        fit_results = []

        for cid, (X_c, y_c) in zip(country_ids, partitions):
            if hasattr(strategy, "dead") and cid in strategy.dead:
                continue

            ratio = 1.0
            if hasattr(strategy, "_ratio") and hasattr(strategy, "_get_battery"):
                ratio = strategy._ratio(strategy._get_battery(cid))

            X_val, y_val = val_parts[cid]
            client = BWAFLClient(cid, X_c, y_c, X_val, y_val, "ENERGY")
            updated_params, num_examples, metrics = client.fit(
                global_params, {"round": rnd, "cid": cid, "compression_ratio": ratio}
            )

            proxy   = SimpleNamespace(cid=cid)
            fit_res = SimpleNamespace(
                parameters=ndarrays_to_parameters(updated_params),
                num_examples=num_examples,
                metrics=metrics,
                status=None,
            )
            fit_results.append((proxy, fit_res))

        if not fit_results:
            print(f"  Round {rnd:3d}: no active clients — stopping.")
            break

        new_params_fl, _ = strategy.aggregate_fit(rnd, fit_results, [])
        if new_params_fl is not None:
            global_params = parameters_to_ndarrays(new_params_fl)

        _, mae = evaluate_global(global_params, X_test, y_test, "ENERGY")
        # Denormalise: MAE was in z-score units → convert to EUR/MWh
        norm = _ENERGY_NORM
        mae_eur = mae * norm.get("std", 1.0)
        mae_history.append(float(mae_eur))

        alive_ids = strategy.log.get("alive_nodes", [[]])[- 1] if strategy.log.get("alive_nodes") else country_ids
        alive_n   = strategy.log["alive"][-1] if strategy.log.get("alive") else len(country_ids)
        comm      = strategy.log["comm_kb"][-1] if strategy.log.get("comm_kb") else 0.0
        print(
            f"  Round {rnd:3d}/{num_rounds} | MAE={mae_eur:.2f} EUR/MWh"
            f" | alive={alive_n}/{len(country_ids)} ({','.join(str(x) for x in alive_ids)})"
            f" | comm={comm:.0f} KB"
        )

    return {
        "mae_history":          mae_history,
        "alive_history":        strategy.log.get("alive", []),
        "alive_nodes_history":  strategy.log.get("alive_nodes", []),
        "comm_kb_history":      strategy.log.get("comm_kb", []),
        "ec_history":           strategy.log.get("ec", []),
    }


def _run_energy_experiment(num_seeds: int) -> None:
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    all_results: Dict[str, dict] = {}

    for seed in range(num_seeds):
        print(f"\n{'#'*60}\n  SEED {seed+1}/{num_seeds}  |  dataset=ENERGY\n{'#'*60}")

        partitions, (X_test, y_test), val_parts, country_ids = prepare_energy(seed)
        n_countries = len(country_ids)

        common = dict(
            num_clients=n_countries,
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=1,
            min_available_clients=1,
            seed=seed,
            initial_batteries=CFG.ENERGY_INITIAL_BATTERY,
        )
        bwafl_common = common  # all strategies share the same fixed batteries

        seed_result: Dict[str, dict] = {}
        sim_args = (partitions, val_parts, X_test, y_test, country_ids, CFG.ENERGY_ROUNDS)

        seed_result["bwa_fl"] = _simulate_energy(
            "BWA-FL", BWAFLStrategy(**bwafl_common), *sim_args
        )
        seed_result["fedavg"] = _simulate_energy(
            "FedAvg", FedAvgLifetime(**common), *sim_args
        )
        seed_result["fedprox"] = _simulate_energy(
            "FedProx (mu=0.01)", FedProxStrategy(mu=0.01, **common), *sim_args
        )
        seed_result["fedavg_topk"] = _simulate_energy(
            "FedAvg + Top-K (r=0.5)", FedAvgTopKStrategy(fixed_ratio=0.5, **common), *sim_args
        )
        seed_result["susfl"] = _simulate_energy(
            "SusFL (threshold=0.3)",
            SusFlSelectionStrategy(
                energy_threshold=CFG.COMPRESSION_THRESHOLD, **common
            ),
            *sim_args,
        )

        all_results[f"seed_{seed}"] = seed_result
        out = os.path.join(CFG.RESULTS_DIR, f"results_energy_seed{seed}.json")
        with open(out, "w") as f:
            json.dump(seed_result, f, indent=2)
        print(f"\nSeed {seed} saved → {out}")

    summary = _aggregate_energy(all_results)
    summary_path = os.path.join(CFG.RESULTS_DIR, "summary_energy.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEnergy summary → {summary_path}")
    _print_energy_table(summary)


def _aggregate_energy(all_results: dict) -> dict:
    methods = list(next(iter(all_results.values())).keys())
    summary: Dict[str, dict] = {}

    def _pad(seqs):
        n = max(len(s) for s in seqs)
        return np.array([s + [s[-1]] * (n - len(s)) for s in seqs], dtype=np.float32)

    for method in methods:
        mae_all, alive_all, comm_all, spatial_all, ec_all = [], [], [], [], []
        for sd in all_results.values():
            mae_all.append(sd[method]["mae_history"])
            alive_all.append(sd[method]["alive_history"])
            comm_all.append(sd[method]["comm_kb_history"])
            spatial_all.append(sd[method]["alive_nodes_history"])
            ec_all.append(sd[method].get("ec_history", []))

        lifetimes = [half_life(seq, total=len(CFG.ENERGY_COUNTRIES)) for seq in alive_all]
        mae_arr   = _pad(mae_all)
        alive_arr = _pad(alive_all)
        comm_arr  = _pad(comm_all)
        ec_arr    = _pad(ec_all) if any(ec_all) else np.zeros_like(alive_arr)

        # Spatial coverage: per round, which countries were alive across all seeds
        # Store first seed's spatial log (deterministic for energy; batteries are fixed)
        summary[method] = {
            "final_mae_mean":        float(mae_arr[:, -1].mean()),
            "final_mae_std":         float(mae_arr[:, -1].std()),
            "network_lifetime_mean": float(np.mean(lifetimes)),
            "network_lifetime_std":  float(np.std(lifetimes)),
            "avg_comm_kb_mean":      float(comm_arr.mean()),
            "mae_history_mean":      mae_arr.mean(axis=0).tolist(),
            "mae_history_std":       mae_arr.std(axis=0).tolist(),
            "alive_history_mean":    alive_arr.mean(axis=0).tolist(),
            "comm_kb_history_mean":  comm_arr.mean(axis=0).tolist(),
            "ec_history_mean":       ec_arr.mean(axis=0).tolist(),
            "ec_history_std":        ec_arr.std(axis=0).tolist(),
            "spatial_log":           spatial_all[0],   # seed-0 spatial timeline
        }
    return summary


def _print_energy_table(summary: dict) -> None:
    labels = {
        "bwa_fl": "BWA-FL (Ours)", "fedavg": "FedAvg",
        "fedprox": "FedProx",      "fedavg_topk": "FedAvg+Top-K",
        "susfl":   "SusFL",
    }
    print("\n" + "=" * 85)
    print(f"{'Method':<22} {'MAE (EUR/MWh)':>15} {'Lifetime (rnd)':>16} {'Comm KB/r':>10} {'Avg EC':>8}")
    print("-" * 85)
    for method, stats in summary.items():
        mae  = f"{stats['final_mae_mean']:.2f} ± {stats['final_mae_std']:.2f}"
        life = f"{stats['network_lifetime_mean']:.0f} ± {stats['network_lifetime_std']:.0f}"
        comm = f"{stats['avg_comm_kb_mean']:.0f}"
        ec_h = stats.get("ec_history_mean", [])
        avg_ec = f"{float(np.mean(ec_h)):.3f}" if ec_h else "N/A"
        print(f"{labels.get(method, method):<22} {mae:>15} {life:>16} {comm:>10} {avg_ec:>8}")
    print("=" * 85)


def _aggregate(all_results: dict) -> dict:
    methods = list(next(iter(all_results.values())).keys())
    summary: Dict[str, dict] = {}

    def _pad(seqs):
        n = max(len(s) for s in seqs)
        return np.array([s + [s[-1]] * (n - len(s)) for s in seqs], dtype=np.float32)

    for method in methods:
        acc_all, alive_all, comm_all, ec_all = [], [], [], []
        for sd in all_results.values():
            acc_all.append(sd[method]["accuracy_history"])
            alive_all.append(sd[method]["alive_history"])
            comm_all.append(sd[method]["comm_kb_history"])
            ec_all.append(sd[method].get("ec_history", []))

        lifetimes = [half_life(seq) for seq in alive_all]
        acc_arr   = _pad(acc_all)
        alive_arr = _pad(alive_all)
        comm_arr  = _pad(comm_all)
        ec_arr    = _pad(ec_all) if any(ec_all) else np.zeros_like(alive_arr)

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
            "ec_history_mean":       ec_arr.mean(axis=0).tolist(),
            "ec_history_std":        ec_arr.std(axis=0).tolist(),
        }
    return summary


def _print_table(summary: dict) -> None:
    labels = {
        "bwa_fl": "BWA-FL (Ours)", "fedavg": "FedAvg",
        "fedprox": "FedProx",      "fedavg_topk": "FedAvg+Top-K",
        "susfl":   "SusFL",
    }
    print("\n" + "=" * 85)
    print(f"{'Method':<22} {'Accuracy (%)':>14} {'Lifetime (rnd)':>16} {'Comm KB/r':>10} {'Avg EC':>8}")
    print("-" * 85)
    for method, stats in summary.items():
        acc  = f"{stats['final_accuracy_mean']*100:.1f} ± {stats['final_accuracy_std']*100:.1f}"
        life = f"{stats['network_lifetime_mean']:.0f} ± {stats['network_lifetime_std']:.0f}"
        comm = f"{stats['avg_comm_kb_mean']:.0f}"
        ec_h = stats.get("ec_history_mean", [])
        avg_ec = f"{float(np.mean(ec_h)):.3f}" if ec_h else "N/A"
        print(f"{labels.get(method, method):<22} {acc:>14} {life:>16} {comm:>10} {avg_ec:>8}")
    print("=" * 85)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HAR", choices=["HAR", "ENERGY"])
    ap.add_argument("--seeds",   type=int, default=CFG.NUM_SEEDS)
    args = ap.parse_args()
    main(dataset=args.dataset, num_seeds=args.seeds)

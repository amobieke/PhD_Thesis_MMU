"""
Ablation Study: Compression Thresholds theta_low x theta_high

Two sub-studies:
  1. 2x2 grid ablation — theta_low in {0.2, 0.3, 0.4, 0.5} x
                          theta_high in {0.5, 0.6, 0.7}
     Skips invalid pairs where theta_low >= theta_high.
     Writes: results/ablation_theta.json

  2. 200-round stability test — best pair (theta_low=0.3, theta_high=0.6)
     vs FedAvg over 200 rounds on HAR.
     Writes: results/ablation_stability.json

Usage:  python ablation_study.py [--stability-only] [--ablation-only]
"""

import argparse
import json
import os

import numpy as np

from config import CFG
from datasets import load_har, partition_dirichlet, build_reference_dataset
from main import simulate, half_life
from strategy import BWAFLStrategy, FedAvgLifetime

THETAS_LOW  = [0.2, 0.3, 0.4, 0.5]
THETAS_HIGH = [0.5, 0.6, 0.7]

STABILITY_THETA_LOW  = 0.3
STABILITY_THETA_HIGH = 0.6
STABILITY_ROUNDS     = 200


def _load_har_data():
    X_train, y_train, X_test, y_test = load_har(CFG.DATA_DIR)
    return X_train, y_train, X_test, y_test


def run_ablation(X_train, y_train, X_test, y_test) -> dict:
    """2x2 grid ablation over theta_low and theta_high."""
    results: dict = {}

    for theta_low in THETAS_LOW:
        for theta_high in THETAS_HIGH:
            if theta_low >= theta_high:
                continue  # invalid tier ordering

            key = f"{theta_low}_{theta_high}"
            print(f"\n{'='*55}\n  theta_low={theta_low}  theta_high={theta_high}\n{'='*55}")
            accs, lifetimes, ec_means = [], [], []

            for seed in range(CFG.NUM_SEEDS):
                partitions = partition_dirichlet(
                    X_train, y_train, CFG.NUM_CLIENTS, CFG.DIRICHLET_ALPHA, seed
                )
                X_ref, y_ref = build_reference_dataset(
                    X_train, y_train, CFG.REF_SAMPLES_PER_CLASS, seed
                )
                strategy = BWAFLStrategy(
                    num_clients=CFG.NUM_CLIENTS,
                    compression_threshold=theta_low,
                    theta_high=theta_high,
                    seed=seed,
                    fraction_fit=1.0,
                    fraction_evaluate=0.0,
                    min_fit_clients=1,
                    min_available_clients=1,
                )
                result = simulate(
                    f"BWA-FL tL={theta_low} tH={theta_high} s={seed}", strategy,
                    partitions, X_ref, y_ref, X_test, y_test, "HAR", CFG.NUM_ROUNDS,
                )
                final_acc = result["accuracy_history"][-1] if result["accuracy_history"] else 0.0
                lifetime  = half_life(strategy.log["alive"])
                ec_hist   = result.get("ec_history", [])
                mean_ec   = float(np.mean(ec_hist)) if ec_hist else 0.0
                accs.append(final_acc)
                lifetimes.append(lifetime)
                ec_means.append(mean_ec)
                print(
                    f"  seed={seed}  acc={final_acc*100:.2f}%"
                    f"  lifetime={lifetime} rds  ec={mean_ec:.3f}"
                )

            results[key] = {
                "theta_low":    theta_low,
                "theta_high":   theta_high,
                "accuracy":     float(np.mean(accs)),
                "accuracy_std": float(np.std(accs)),
                "lifetime":     float(np.mean(lifetimes)),
                "lifetime_std": float(np.std(lifetimes)),
                "ec_mean":      float(np.mean(ec_means)),
            }

    return results


def run_stability(X_train, y_train, X_test, y_test) -> dict:
    """200-round stability test: BWA-FL (best theta) vs FedAvg."""
    stability: dict = {}

    for label, strategy_fn in [
        ("bwa_fl", lambda seed: BWAFLStrategy(
            num_clients=CFG.NUM_CLIENTS,
            compression_threshold=STABILITY_THETA_LOW,
            theta_high=STABILITY_THETA_HIGH,
            seed=seed,
            fraction_fit=1.0, fraction_evaluate=0.0,
            min_fit_clients=1, min_available_clients=1,
        )),
        ("fedavg", lambda seed: FedAvgLifetime(
            num_clients=CFG.NUM_CLIENTS,
            seed=seed,
            fraction_fit=1.0, fraction_evaluate=0.0,
            min_fit_clients=1, min_available_clients=1,
        )),
    ]:
        print(f"\n{'='*55}\n  Stability: {label} ({STABILITY_ROUNDS} rounds)\n{'='*55}")
        acc_all, alive_all, ec_all = [], [], []

        for seed in range(CFG.NUM_SEEDS):
            partitions = partition_dirichlet(
                X_train, y_train, CFG.NUM_CLIENTS, CFG.DIRICHLET_ALPHA, seed
            )
            X_ref, y_ref = build_reference_dataset(
                X_train, y_train, CFG.REF_SAMPLES_PER_CLASS, seed
            )
            strategy = strategy_fn(seed)
            result = simulate(
                f"{label} stability seed={seed}", strategy,
                partitions, X_ref, y_ref, X_test, y_test, "HAR", STABILITY_ROUNDS,
            )
            acc_all.append(result["accuracy_history"])
            alive_all.append(result["alive_history"])
            ec_all.append(result.get("ec_history", []))

        def _pad(seqs):
            n = max(len(s) for s in seqs)
            return np.array([s + [s[-1]] * (n - len(s)) for s in seqs], dtype=np.float32)

        acc_arr   = _pad(acc_all)
        alive_arr = _pad(alive_all)
        ec_arr    = _pad(ec_all) if any(ec_all) else np.zeros_like(alive_arr)
        lifetimes = [half_life(seq) for seq in alive_all]

        stability[label] = {
            "theta_low":             STABILITY_THETA_LOW,
            "theta_high":            STABILITY_THETA_HIGH,
            "rounds":                STABILITY_ROUNDS,
            "final_accuracy_mean":   float(acc_arr[:, -1].mean()),
            "final_accuracy_std":    float(acc_arr[:, -1].std()),
            "network_lifetime_mean": float(np.mean(lifetimes)),
            "network_lifetime_std":  float(np.std(lifetimes)),
            "accuracy_history_mean": acc_arr.mean(axis=0).tolist(),
            "accuracy_history_std":  acc_arr.std(axis=0).tolist(),
            "alive_history_mean":    alive_arr.mean(axis=0).tolist(),
            "ec_history_mean":       ec_arr.mean(axis=0).tolist(),
        }
        print(
            f"  Final acc={stability[label]['final_accuracy_mean']*100:.2f}%"
            f"  lifetime={stability[label]['network_lifetime_mean']:.0f} rds"
        )

    return stability


def main(run_abl: bool = True, run_stab: bool = True) -> None:
    os.makedirs(CFG.RESULTS_DIR, exist_ok=True)
    X_train, y_train, X_test, y_test = _load_har_data()

    if run_abl:
        results = run_ablation(X_train, y_train, X_test, y_test)
        out = os.path.join(CFG.RESULTS_DIR, "ablation_theta.json")
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nAblation saved → {out}")
        print(f"\n{'theta_low':>10} {'theta_high':>11} {'acc%':>8} {'lifetime':>10} {'ec':>8}")
        print("-" * 55)
        for key, s in results.items():
            print(
                f"  {s['theta_low']:>8}  {s['theta_high']:>10}"
                f"  {s['accuracy']*100:>6.2f}±{s['accuracy_std']*100:.2f}"
                f"  {s['lifetime']:>6.1f}±{s['lifetime_std']:.1f}"
                f"  {s['ec_mean']:>6.3f}"
            )

    if run_stab:
        stability = run_stability(X_train, y_train, X_test, y_test)
        out = os.path.join(CFG.RESULTS_DIR, "ablation_stability.json")
        with open(out, "w") as f:
            json.dump(stability, f, indent=2)
        print(f"\nStability saved → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stability-only", action="store_true")
    ap.add_argument("--ablation-only",  action="store_true")
    args = ap.parse_args()
    run_abl  = not args.stability_only
    run_stab = not args.ablation_only
    main(run_abl=run_abl, run_stab=run_stab)
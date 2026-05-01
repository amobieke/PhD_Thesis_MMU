"""
FL aggregation strategies for BWA-FL experiments.

Classes
-------
BWAFLStrategy      — battery × quality weighted aggregation with adaptive Top-K.
FedProxStrategy    — FedAvg with proximal regularisation (battery tracking added).
FedAvgTopKStrategy — FedAvg with fixed Top-K compression (ratio=0.5).
FedAvgLifetime     — Vanilla FedAvg augmented with battery tracking for lifetime logging.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import flwr as fl
from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy
from flwr.common import (
    FitIns,
    FitRes,
    Parameters,
    Scalar,
    NDArrays,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

from config import CFG


# ── Gradient-compression utilities ────────────────────────────────────────────

def top_k_sparsify(arr: np.ndarray, ratio: float) -> np.ndarray:
    """Retain the `ratio` fraction of elements with largest absolute value."""
    if ratio >= 1.0:
        return arr
    flat = arr.ravel()
    k = max(1, int(len(flat) * ratio))
    threshold_indices = np.argpartition(np.abs(flat), -k)[-k:]
    out = np.zeros_like(flat)
    out[threshold_indices] = flat[threshold_indices]
    return out.reshape(arr.shape)


def sparsify(params: NDArrays, ratio: float) -> NDArrays:
    return [top_k_sparsify(p, ratio) for p in params]


def weighted_aggregate(contributions: List[Tuple[NDArrays, float]]) -> NDArrays:
    """Compute a weighted average of a list of (param_arrays, weight) pairs."""
    total = sum(w for _, w in contributions)
    result: Optional[NDArrays] = None
    for arrays, w in contributions:
        normed = w / total
        if result is None:
            result = [a * normed for a in arrays]
        else:
            for i, a in enumerate(arrays):
                result[i] += a * normed
    return result  # type: ignore[return-value]


def _init_batteries(num_clients: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    return {
        str(i): float(rng.uniform(CFG.INITIAL_BATTERY_MIN, CFG.INITIAL_BATTERY_MAX))
        for i in range(num_clients)
    }


# ── BWA-FL ────────────────────────────────────────────────────────────────────

class BWAFLStrategy(FedAvg):
    """
    Battery-Weighted Aggregation for Federated Learning (BWA-FL).

    Per round:
      1. Assigns compression tier (ρ ∈ {0.1, 0.5, 1.0}) based on Bi(t).
      2. Applies Top-K sparsification to parameter *updates* (Δw = w_local − w_global).
      3. Weights updates by wi = Bi × Qi (battery × data-quality).
      4. Decays battery by δ · ρi per round.
    """

    def __init__(
        self,
        num_clients: int = CFG.NUM_CLIENTS,
        drain_coefficient: float = CFG.DRAIN_COEFFICIENT,
        compression_threshold: float = CFG.COMPRESSION_THRESHOLD,
        dead_threshold: float = CFG.DEAD_THRESHOLD,
        seed: int = CFG.SEED,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_clients = num_clients
        self.drain_coeff = drain_coefficient
        self.theta = compression_threshold
        self.dead_thresh = dead_threshold

        self.batteries: Dict[str, float] = _init_batteries(num_clients, seed)
        self.dead: set = set()
        self.global_params: Optional[NDArrays] = None

        self.log: Dict[str, List] = {
            "round": [], "alive": [], "comm_kb": [], "avg_battery": []
        }

    # ── helpers ───────────────────────────────────────────────────────────────

    def _ratio(self, battery: float) -> float:
        if battery < self.theta:
            return 0.1   # Critical tier
        if battery < 0.6:
            return 0.5   # Low tier
        return 1.0        # Healthy tier

    def _decay(self, cid: str) -> None:
        ratio = self._ratio(self.batteries[cid])
        self.batteries[cid] = max(0.0, self.batteries[cid] - self.drain_coeff * ratio)
        if self.batteries[cid] < self.dead_thresh:
            self.dead.add(cid)

    # ── Flower overrides ──────────────────────────────────────────────────────

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        if self.global_params is None:
            self.global_params = parameters_to_ndarrays(parameters)

        configs = []
        for cid, proxy in client_manager.all().items():
            if cid in self.dead:
                continue
            ratio = self._ratio(self.batteries.get(cid, 1.0))
            cfg = {
                "round": server_round,
                "cid": cid,
                "compression_ratio": ratio,
            }
            configs.append((proxy, FitIns(parameters, cfg)))
        return configs

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        updates_list: List[Tuple[str, NDArrays]] = []
        val_losses: Dict[str, float] = {}
        comm_bytes = 0

        for proxy, fit_res in results:
            cid = proxy.cid
            local = parameters_to_ndarrays(fit_res.parameters)

            # Parameter update Δw = w_local − w_global
            if self.global_params is not None:
                delta = [loc - glb for loc, glb in zip(local, self.global_params)]
            else:
                delta = local

            # Apply Top-K sparsification to the update
            ratio = self._ratio(self.batteries.get(cid, 1.0))
            delta_c = sparsify(delta, ratio)

            # Accumulate communication cost (non-zero FP32 elements)
            comm_bytes += sum(int(np.count_nonzero(d)) for d in delta_c) * 4

            val_losses[cid] = float(fit_res.metrics.get("val_loss", 1.0))
            updates_list.append((cid, delta_c))

        # ── Data-quality scores: min-max normalise val_loss, then invert ─────
        losses = np.array(list(val_losses.values()))
        lo, hi = losses.min(), losses.max()
        span = (hi - lo) if (hi - lo) > 1e-8 else 1.0
        quality: Dict[str, float] = {
            cid: 1.0 - (val_losses[cid] - lo) / span for cid in val_losses
        }

        # ── Battery × Quality weighting ───────────────────────────────────────
        contributions: List[Tuple[NDArrays, float]] = []
        for cid, delta_c in updates_list:
            bi = self.batteries.get(cid, 1.0)
            qi = quality.get(cid, 0.5)
            wi = max(bi * qi, 1e-8)   # guard against zero
            contributions.append((delta_c, wi))

        agg_delta = weighted_aggregate(contributions)

        # ── Apply aggregated update to global model ───────────────────────────
        if self.global_params is not None:
            new_params = [g + d for g, d in zip(self.global_params, agg_delta)]
        else:
            new_params = agg_delta
        self.global_params = new_params

        # ── Battery decay ─────────────────────────────────────────────────────
        for cid, _ in updates_list:
            self._decay(cid)

        # ── Logging ───────────────────────────────────────────────────────────
        alive = self.num_clients - len(self.dead)
        comm_kb = comm_bytes / 1024
        self.log["round"].append(server_round)
        self.log["alive"].append(alive)
        self.log["comm_kb"].append(comm_kb)
        self.log["avg_battery"].append(float(np.mean(list(self.batteries.values()))))

        return (
            ndarrays_to_parameters(new_params),
            {"alive_nodes": alive, "comm_kb": comm_kb},
        )


# ── FedAvg + lifetime tracking ────────────────────────────────────────────────

class FedAvgLifetime(FedAvg):
    """Vanilla FedAvg with battery tracking so network lifetime is measurable."""

    def __init__(self, num_clients: int = CFG.NUM_CLIENTS, seed: int = CFG.SEED, **kwargs):
        super().__init__(**kwargs)
        self.num_clients = num_clients
        self.batteries = _init_batteries(num_clients, seed)
        self.dead: set = set()
        self.log: Dict[str, List] = {"round": [], "alive": [], "comm_kb": []}
        self._P: Optional[int] = None   # gradient dimension (set on first call)

    def aggregate_fit(self, server_round, results, failures):
        agg, metrics = super().aggregate_fit(server_round, results, failures)

        if agg is not None and self._P is None:
            self._P = sum(p.size for p in parameters_to_ndarrays(agg))

        for proxy, _ in results:
            cid = proxy.cid
            self.batteries[cid] = max(
                0.0, self.batteries.get(cid, 1.0) - CFG.DRAIN_COEFFICIENT
            )
            if self.batteries[cid] < CFG.DEAD_THRESHOLD:
                self.dead.add(cid)

        alive = self.num_clients - len(self.dead)
        comm_kb = (len(results) * (self._P or 0) * 4) / 1024
        self.log["round"].append(server_round)
        self.log["alive"].append(alive)
        self.log["comm_kb"].append(comm_kb)
        return agg, metrics


# ── FedProx + lifetime tracking ───────────────────────────────────────────────

class FedProxStrategy(FedAvgLifetime):
    """
    FedAvg with proximal regularisation (mu=0.01).
    The proximal term is signalled to clients via config; clients must honour it.
    Battery tracking is inherited from FedAvgLifetime.
    """

    def __init__(self, mu: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.mu = mu

    def configure_fit(self, server_round, parameters, client_manager):
        base = super().configure_fit(server_round, parameters, client_manager)
        # Inject mu into every client config
        return [
            (proxy, FitIns(fi.parameters, {**fi.config, "mu": self.mu}))
            for proxy, fi in base
        ]


# ── FedAvg + fixed Top-K ──────────────────────────────────────────────────────

class FedAvgTopKStrategy(FedAvg):
    """FedAvg with a fixed compression ratio applied uniformly to all nodes."""

    def __init__(
        self,
        fixed_ratio: float = 0.5,
        num_clients: int = CFG.NUM_CLIENTS,
        seed: int = CFG.SEED,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fixed_ratio = fixed_ratio
        self.num_clients = num_clients
        self.batteries = _init_batteries(num_clients, seed)
        self.dead: set = set()
        self.global_params: Optional[NDArrays] = None
        self.log: Dict[str, List] = {"round": [], "alive": [], "comm_kb": []}

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        if self.global_params is None:
            self.global_params = parameters_to_ndarrays(results[0][1].parameters)

        contributions: List[Tuple[NDArrays, float]] = []
        comm_bytes = 0

        for proxy, fit_res in results:
            cid = proxy.cid
            local = parameters_to_ndarrays(fit_res.parameters)
            delta = [loc - glb for loc, glb in zip(local, self.global_params)]
            delta_c = sparsify(delta, self.fixed_ratio)
            comm_bytes += sum(int(np.count_nonzero(d)) for d in delta_c) * 4
            contributions.append((delta_c, float(fit_res.num_examples)))

        agg_delta = weighted_aggregate(contributions)
        new_params = [g + d for g, d in zip(self.global_params, agg_delta)]
        self.global_params = new_params

        for proxy, _ in results:
            cid = proxy.cid
            self.batteries[cid] = max(
                0.0,
                self.batteries.get(cid, 1.0) - CFG.DRAIN_COEFFICIENT * self.fixed_ratio,
            )
            if self.batteries[cid] < CFG.DEAD_THRESHOLD:
                self.dead.add(cid)

        alive = self.num_clients - len(self.dead)
        comm_kb = comm_bytes / 1024
        self.log["round"].append(server_round)
        self.log["alive"].append(alive)
        self.log["comm_kb"].append(comm_kb)

        return (
            ndarrays_to_parameters(new_params),
            {"alive_nodes": alive, "comm_kb": comm_kb},
        )

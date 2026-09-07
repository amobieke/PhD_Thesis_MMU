"""
FL aggregation strategies for BWA-FL experiments.

Classes
-------
BWAFLStrategy          — battery × quality weighted aggregation with adaptive Top-K
                          and error-feedback with per-layer L2 norm clipping.
FedAvgLifetime         — Vanilla FedAvg augmented with battery tracking for lifetime logging.
FedProxStrategy        — FedAvg with proximal regularisation (battery tracking added).
FedAvgTopKStrategy     — FedAvg with fixed Top-K compression (ratio=0.5).
SusFlSelectionStrategy — SusFL-inspired energy-threshold client selection baseline.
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

def peukert_factor(battery: float, theta_high: float = 0.6, k: float = 0.5) -> float:
    """
    Non-linear drain multiplier inspired by the Peukert equation for LiFePO4 cells.

    Returns 1.0 in the Healthy tier (B >= theta_high). Below theta_high the factor
    rises linearly to (1 + k) at B=0, modelling the sharp increase in internal
    resistance near the lower voltage plateau that causes effective capacity to
    contract faster than a linear drain model predicts (Doerffel & Sharkh 2006).

    k=0.5 means a fully-depleted cell experiences 1.5× the nominal drain rate.
    """
    if battery >= theta_high:
        return 1.0
    return 1.0 + k * (theta_high - battery) / theta_high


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


def _init_battery_pool(num_clients: int, seed: int) -> List[float]:
    """Pre-generate battery levels; assigned lazily to virtual cids on first encounter."""
    rng = np.random.default_rng(seed)
    return list(rng.uniform(CFG.INITIAL_BATTERY_MIN, CFG.INITIAL_BATTERY_MAX, num_clients))


# ── BWA-FL ────────────────────────────────────────────────────────────────────

class BWAFLStrategy(FedAvg):
    """
    Battery-Weighted Aggregation for Federated Learning (BWA-FL).

    Per round:
      1. Assigns compression tier (rho in {0.1, 0.5, 1.0}) based on Bi(t).
      2. Applies Top-K sparsification to parameter *updates* (delta_w = w_local - w_global)
         with error-feedback compensation and per-layer L2 norm clipping to bound
         residual accumulation over long training runs.
      3. Weights updates by wi = Bi x Qi (battery x data-quality).
      4. Decays battery by delta * rho_i per round.

    Parameters
    ----------
    compression_threshold : float
        theta_low: boundary between Critical (rho=0.1) and Low (rho=0.5) tiers.
    theta_high : float
        theta_high: boundary between Low (rho=0.5) and Healthy (rho=1.0) tiers.
    initial_batteries : optional dict {cid -> initial_level}
        When provided (energy experiment), batteries are fixed per node rather
        than drawn from a random pool.  Enables spatial coverage tracking.
    error_clip_norm : float
        L2 norm clip threshold for error-feedback residuals.
    """

    def __init__(
        self,
        num_clients: int = CFG.NUM_CLIENTS,
        drain_coefficient: float = CFG.DRAIN_COEFFICIENT,
        compression_threshold: float = CFG.COMPRESSION_THRESHOLD,
        theta_high: float = 0.6,
        dead_threshold: float = CFG.DEAD_THRESHOLD,
        seed: int = CFG.SEED,
        initial_batteries: Optional[Dict[str, float]] = None,
        error_clip_norm: float = 1.0,
        peukert_k: float = 0.0,
        warmup_rounds: int = 0,
        theta_final: float = 0.4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_clients = num_clients
        self.drain_coeff = drain_coefficient
        self.theta = compression_threshold   # theta_low: Critical/Low boundary
        self.theta_high = theta_high         # theta_high: Low/Healthy boundary
        self.dead_thresh = dead_threshold
        self.error_clip_norm = error_clip_norm
        self.peukert_k = peukert_k           # 0.0 = linear; 0.5 = Peukert non-linear
        self.warmup_rounds = warmup_rounds
        self.theta_final = theta_final
        self._current_round: int = 0

        self._fixed_batteries = initial_batteries
        self._battery_pool = _init_battery_pool(num_clients, seed)
        self.batteries: Dict[str, float] = {}
        if initial_batteries:
            self.batteries = dict(initial_batteries)
        self.dead: set = set()
        self.global_params: Optional[NDArrays] = None

        # Error feedback buffers: cid -> list of per-layer residual arrays
        self.error_buffers: Dict[str, List[np.ndarray]] = {}

        self.log: Dict[str, List] = {
            "round": [], "alive": [], "comm_kb": [], "avg_battery": [],
            "alive_nodes": [], "ec": [],
        }

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_battery(self, cid: str) -> float:
        if cid not in self.batteries:
            if self._fixed_batteries and cid in self._fixed_batteries:
                self.batteries[cid] = self._fixed_batteries[cid]
            else:
                idx = len(self.batteries)
                self.batteries[cid] = self._battery_pool[idx % len(self._battery_pool)]
        return self.batteries[cid]

    def _ratio(self, battery: float) -> float:
        if self.warmup_rounds > 0 and self._current_round > 0:
            t = min(self._current_round, self.warmup_rounds)
            theta_low = self.theta + (self.theta_final - self.theta) * t / self.warmup_rounds
        else:
            theta_low = self.theta
        if battery < theta_low:
            return 0.1   # Critical tier
        if battery < self.theta_high:
            return 0.5   # Low tier
        return 1.0        # Healthy tier

    def _decay(self, cid: str) -> None:
        b = self._get_battery(cid)
        ratio = self._ratio(b)
        pf = peukert_factor(b, self.theta_high, self.peukert_k) if self.peukert_k > 0 else 1.0
        self.batteries[cid] = max(0.0, b - self.drain_coeff * ratio * pf)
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
            ratio = self._ratio(self._get_battery(cid))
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
        self._current_round = server_round
        if not results:
            return None, {}

        updates_list: List[Tuple[str, NDArrays]] = []
        val_losses: Dict[str, float] = {}
        comm_bytes = 0

        for proxy, fit_res in results:
            cid = proxy.cid
            local = parameters_to_ndarrays(fit_res.parameters)

            # Parameter update delta_w = w_local - w_global
            if self.global_params is not None:
                delta = [loc - glb for loc, glb in zip(local, self.global_params)]
            else:
                delta = local

            # Error-feedback compensation: add accumulated residual from prior round
            if cid not in self.error_buffers:
                self.error_buffers[cid] = [np.zeros_like(d) for d in delta]
            delta_compensated = [d + e for d, e in zip(delta, self.error_buffers[cid])]

            # Top-K sparsification on the compensated update
            ratio = self._ratio(self.batteries.get(cid, 1.0))
            delta_c = sparsify(delta_compensated, ratio)

            # Clip residual norm to prevent unbounded buffer growth
            residual = [dc - dl for dc, dl in zip(delta_compensated, delta_c)]
            clipped_residual = []
            for r in residual:
                r_norm = float(np.linalg.norm(r))
                if r_norm > self.error_clip_norm:
                    r = r * (self.error_clip_norm / r_norm)
                clipped_residual.append(r)
            self.error_buffers[cid] = clipped_residual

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
            wi = max(bi * qi, 1e-8)
            contributions.append((delta_c, wi))

        agg_delta = weighted_aggregate(contributions)

        # ── Apply aggregated update to global model ───────────────────────────
        if self.global_params is not None:
            new_params = [g + d for g, d in zip(self.global_params, agg_delta)]
        else:
            new_params = agg_delta
        self.global_params = new_params

        # ── Effective Coverage: EC(t) = sum_i rho_i(t) / N (pre-decay) ───────
        # Computed before decay so rho reflects what was transmitted this round
        ec = sum(self._ratio(self.batteries.get(cid, 1.0)) for cid, _ in updates_list)
        ec /= self.num_clients

        # ── Battery decay ─────────────────────────────────────────────────────
        for cid, _ in updates_list:
            self._decay(cid)

        # ── Logging ───────────────────────────────────────────────────────────
        alive = self.num_clients - len(self.dead)
        comm_kb = comm_bytes / 1024
        alive_ids = sorted(set(self.batteries.keys()) - self.dead)
        self.log["round"].append(server_round)
        self.log["alive"].append(alive)
        self.log["comm_kb"].append(comm_kb)
        self.log["avg_battery"].append(float(np.mean(list(self.batteries.values()))))
        self.log["alive_nodes"].append(alive_ids)
        self.log["ec"].append(ec)

        return (
            ndarrays_to_parameters(new_params),
            {"alive_nodes": alive, "comm_kb": comm_kb},
        )


# ── FedAvg + lifetime tracking ────────────────────────────────────────────────

class FedAvgLifetime(FedAvg):
    """Vanilla FedAvg with battery tracking so network lifetime is measurable."""

    def __init__(
        self,
        num_clients: int = CFG.NUM_CLIENTS,
        seed: int = CFG.SEED,
        initial_batteries: Optional[Dict[str, float]] = None,
        peukert_k: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_clients = num_clients
        self._battery_pool = _init_battery_pool(num_clients, seed)
        self._fixed_batteries = initial_batteries
        self.batteries: Dict[str, float] = dict(initial_batteries) if initial_batteries else {}
        self.dead: set = set()
        self.peukert_k = peukert_k
        self.log: Dict[str, List] = {
            "round": [], "alive": [], "comm_kb": [], "alive_nodes": [], "ec": []
        }
        self._P: Optional[int] = None

    def _get_battery(self, cid: str) -> float:
        if cid not in self.batteries:
            if self._fixed_batteries and cid in self._fixed_batteries:
                self.batteries[cid] = self._fixed_batteries[cid]
            else:
                idx = len(self.batteries)
                self.batteries[cid] = self._battery_pool[idx % len(self._battery_pool)]
        return self.batteries[cid]

    def aggregate_fit(self, server_round, results, failures):
        agg, metrics = super().aggregate_fit(server_round, results, failures)

        if agg is not None and self._P is None:
            self._P = sum(p.size for p in parameters_to_ndarrays(agg))

        for proxy, _ in results:
            cid = proxy.cid
            b = self._get_battery(cid)
            pf = peukert_factor(b, k=self.peukert_k) if self.peukert_k > 0 else 1.0
            self.batteries[cid] = max(0.0, b - CFG.DRAIN_COEFFICIENT * pf)
            if self.batteries[cid] < CFG.DEAD_THRESHOLD:
                self.dead.add(cid)

        alive = self.num_clients - len(self.dead)
        comm_kb = (len(results) * (self._P or 0) * 4) / 1024
        # FedAvg: all participating nodes transmit full gradients (rho=1.0)
        ec = len(results) / self.num_clients
        alive_ids = sorted(set(self.batteries.keys()) - self.dead)
        self.log["round"].append(server_round)
        self.log["alive"].append(alive)
        self.log["comm_kb"].append(comm_kb)
        self.log["alive_nodes"].append(alive_ids)
        self.log["ec"].append(ec)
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
        initial_batteries: Optional[Dict[str, float]] = None,
        peukert_k: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fixed_ratio = fixed_ratio
        self.num_clients = num_clients
        self._battery_pool = _init_battery_pool(num_clients, seed)
        self._fixed_batteries = initial_batteries
        self.batteries: Dict[str, float] = dict(initial_batteries) if initial_batteries else {}
        self.dead: set = set()
        self.peukert_k = peukert_k
        self.global_params: Optional[NDArrays] = None
        self.log: Dict[str, List] = {
            "round": [], "alive": [], "comm_kb": [], "alive_nodes": [], "ec": []
        }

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
            if cid not in self.batteries:
                if self._fixed_batteries and cid in self._fixed_batteries:
                    self.batteries[cid] = self._fixed_batteries[cid]
                else:
                    idx = len(self.batteries)
                    self.batteries[cid] = self._battery_pool[idx % len(self._battery_pool)]
            b = self.batteries[cid]
            pf = peukert_factor(b, k=self.peukert_k) if self.peukert_k > 0 else 1.0
            self.batteries[cid] = max(0.0, b - CFG.DRAIN_COEFFICIENT * self.fixed_ratio * pf)
            if self.batteries[cid] < CFG.DEAD_THRESHOLD:
                self.dead.add(cid)

        alive = self.num_clients - len(self.dead)
        comm_kb = comm_bytes / 1024
        # Fixed ratio for all participating nodes
        ec = len(results) * self.fixed_ratio / self.num_clients
        alive_ids = sorted(set(self.batteries.keys()) - self.dead)
        self.log["round"].append(server_round)
        self.log["alive"].append(alive)
        self.log["comm_kb"].append(comm_kb)
        self.log["alive_nodes"].append(alive_ids)
        self.log["ec"].append(ec)

        return (
            ndarrays_to_parameters(new_params),
            {"alive_nodes": alive, "comm_kb": comm_kb},
        )


# ── SusFL-inspired client selection ──────────────────────────────────────────

class SusFlSelectionStrategy(FedAvgLifetime):
    """
    SusFL-inspired energy-threshold client selection baseline (Chen et al. 2024).

    Nodes with B_i < energy_threshold are excluded from aggregation each round.
    Excluded nodes retain their energy (no drain); only selected nodes drain.

    Effective Coverage EC(t) = |selected(t)| / N reflects that excluded nodes
    contribute rho=0 to gradient information flow, creating coverage gaps even
    when those nodes are technically still alive.

    This contrasts with BWA-FL, which keeps all alive nodes contributing at
    reduced rho (0.1 or 0.5) rather than dropping them entirely.
    """

    def __init__(self, energy_threshold: float = CFG.COMPRESSION_THRESHOLD, **kwargs):
        super().__init__(**kwargs)
        self.energy_threshold = energy_threshold

    def aggregate_fit(self, server_round, results, failures):
        # Partition into selected (B >= threshold) and excluded (B < threshold)
        selected = [
            (p, r) for p, r in results
            if self._get_battery(p.cid) >= self.energy_threshold
        ]
        # Fallback: prevent full collapse when all nodes are below threshold
        if not selected:
            selected = results

        # Only selected nodes participate — they drain; excluded nodes conserve energy.
        # FedAvgLifetime.aggregate_fit uses len(results) for EC, which equals
        # len(selected) here, giving EC = |selected| / N. Correct for SusFL.
        return super().aggregate_fit(server_round, selected, failures)
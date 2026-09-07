"""
Dataset loading and client partitioning for BWA-FL experiments.

HAR    — UCI HAR dataset, downloaded automatically on first run.
ENERGY — European electricity price data (Ember Climate, 10 EU countries).
"""

import io
import os
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import requests
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import CFG

HAR_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases"
    "/00240/UCI%20HAR%20Dataset.zip"
)


# ── HAR ───────────────────────────────────────────────────────────────────────

def _download_har(data_dir: str) -> str:
    har_dir = os.path.join(data_dir, "UCI HAR Dataset")
    if os.path.isdir(har_dir):
        return har_dir
    os.makedirs(data_dir, exist_ok=True)
    print("Downloading UCI HAR dataset …")
    resp = requests.get(HAR_URL, timeout=120, stream=True)
    resp.raise_for_status()
    raw = b"".join(
        chunk for chunk in tqdm(resp.iter_content(1 << 20), unit="MB")
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        zf.extractall(data_dir)
    print(f"Extracted to: {har_dir}")
    return har_dir


def _read_har_signals(inertial_dir: str) -> np.ndarray:
    """Return array of shape (N, 9, 128) — channels first for Conv1d."""
    signals = []
    for fname in sorted(os.listdir(inertial_dir)):
        if fname.endswith(".txt"):
            signals.append(np.loadtxt(os.path.join(inertial_dir, fname)))
    arr = np.stack(signals, axis=-1)   # (N, 128, 9)
    return arr.transpose(0, 2, 1).astype(np.float32)  # (N, 9, 128)


def load_har(data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_test, y_test), normalised, channels first."""
    har_dir = _download_har(data_dir)

    X_train = _read_har_signals(os.path.join(har_dir, "train", "Inertial Signals"))
    y_train = np.loadtxt(os.path.join(har_dir, "train", "y_train.txt"), dtype=int) - 1
    X_test  = _read_har_signals(os.path.join(har_dir, "test",  "Inertial Signals"))
    y_test  = np.loadtxt(os.path.join(har_dir, "test",  "y_test.txt"),  dtype=int) - 1

    # Standardise per-channel using train statistics
    mean = X_train.mean(axis=(0, 2), keepdims=True)   # (1, 9, 1)
    std  = X_train.std(axis=(0, 2),  keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_test  = (X_test  - mean) / std

    return X_train, y_train, X_test, y_test


def partition_dirichlet(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Dirichlet (alpha) partition of (X, y) into num_clients non-IID subsets."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_idx: List[List[int]] = [[] for _ in range(num_clients)]

    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        counts = (proportions * len(idx)).astype(int)
        counts[-1] = len(idx) - counts[:-1].sum()   # absorb rounding error
        start = 0
        for cid, cnt in enumerate(counts):
            client_idx[cid].extend(idx[start : start + cnt].tolist())
            start += cnt

    return [(X[np.array(idx)], y[np.array(idx)]) for idx in client_idx]


def build_reference_dataset(
    X: np.ndarray, y: np.ndarray, samples_per_class: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Small balanced reference set used server-side for quality estimation."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=min(samples_per_class, len(idx)), replace=False)
        xs.append(X[chosen])
        ys.append(y[chosen])
    return np.concatenate(xs), np.concatenate(ys)



# ── DataLoader helpers ────────────────────────────────────────────────────────

class NumpyDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def make_dataloader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True
) -> DataLoader:
    return DataLoader(NumpyDataset(X, y), batch_size=batch_size, shuffle=shuffle)


# ── Energy market dataset (European day-ahead price forecasting) ───────────────

class RegressionDataset(Dataset):
    """Float targets for regression (vs NumpyDataset which uses long targets)."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def make_regression_dataloader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True
) -> DataLoader:
    return DataLoader(RegressionDataset(X, y), batch_size=batch_size, shuffle=shuffle)


def _make_price_series(country: str, n_hours: int, seed: int) -> np.ndarray:
    """
    Synthetic hourly day-ahead price series (EUR/MWh) for one country.

    Reproduces key statistical properties of 2022 European electricity prices:
    hour-of-day profile, weekday/weekend effect, random spikes.
    Used as fallback when no Ember CSV is found in ./data/.
    """
    from config import CFG
    rng = np.random.default_rng(seed + hash(country) % (2**31))
    mu, sigma = CFG.ENERGY_PRICE_PARAMS[country]

    hours = np.arange(n_hours)
    # Hour-of-day seasonality: peak 08-20h
    hour_profile = 1.0 + 0.25 * np.sin(np.pi * (hours % 24 - 6) / 14) * (
        (hours % 24 >= 6) & (hours % 24 <= 20)
    )
    # Day-of-week: weekends 15% lower
    dow = (hours // 24) % 7
    weekday_effect = np.where(dow < 5, 1.0, 0.85)
    # Correlated base noise (AR(1) with ρ=0.85)
    noise = np.zeros(n_hours)
    noise[0] = rng.normal(0, sigma)
    for t in range(1, n_hours):
        noise[t] = 0.85 * noise[t - 1] + rng.normal(0, sigma * 0.53)
    # Rare price spikes (scarcity events)
    spike_mask = rng.random(n_hours) < 0.005
    noise += spike_mask * rng.uniform(100, 300, n_hours)

    prices = mu * hour_profile * weekday_effect + noise
    return np.clip(prices, 0, None).astype(np.float32)


def load_ember_europe(
    data_dir: str,
    countries: List[str],
    n_hours: int = 8760,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], float, float]:
    """
    Load hourly day-ahead electricity prices per country.

    Looks for  <data_dir>/ember_europe_hourly.csv  with columns:
        country (ISO-2), datetime (ISO-8601), price_eur_mwh (float)

    If the file is absent, generates synthetic data matching 2022 European
    energy-crisis price statistics and saves it so subsequent runs use it.

    Returns
    -------
    prices : dict[country -> (n_hours,) float32 array] — raw, unscaled
    global_mean, global_std : computed from training split for normalisation
    """
    csv_path = os.path.join(data_dir, "ember_europe_hourly.csv")
    os.makedirs(data_dir, exist_ok=True)

    if os.path.isfile(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path, parse_dates=["datetime"])
        prices: Dict[str, np.ndarray] = {}
        for c in countries:
            sub = df[df["country"] == c].sort_values("datetime")["price_eur_mwh"].values
            prices[c] = sub[:n_hours].astype(np.float32)
    else:
        print(
            f"[datasets] ember_europe_hourly.csv not found in {data_dir}.\n"
            "           Generating synthetic 2022-style European price data.\n"
            "           Replace with real Ember/ENTSO-E data for publication."
        )
        prices = {c: _make_price_series(c, n_hours, seed) for c in countries}
        import pandas as pd
        rows = []
        base = pd.Timestamp("2022-01-01")
        for c, arr in prices.items():
            for h, v in enumerate(arr):
                rows.append({"country": c, "datetime": base + pd.Timedelta(hours=h),
                             "price_eur_mwh": float(v)})
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"           Saved synthetic data → {csv_path}")

    # Global mean/std from training split (first 70%) for normalisation
    train_end = int(n_hours * 0.70)
    all_train = np.concatenate([p[:train_end] for p in prices.values()])
    global_mean = float(all_train.mean())
    global_std  = float(all_train.std()) + 1e-8
    return prices, global_mean, global_std


def make_energy_sequences(
    prices: np.ndarray,
    lookback: int,
    horizon: int,
    mean: float,
    std: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sliding-window sequences from a normalised price series.

    X : (N, lookback)  — z-score normalised lookback window
    y : (N, horizon)   — z-score normalised forecast targets
    """
    p = (prices - mean) / std
    X, y = [], []
    for i in range(lookback, len(p) - horizon + 1):
        X.append(p[i - lookback:i])
        y.append(p[i:i + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def partition_energy(
    prices: Dict[str, np.ndarray],
    lookback: int,
    horizon: int,
    mean: float,
    std: float,
    train_frac: float = 0.70,
    val_frac: float = 0.20,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]],
           Dict[str, Tuple[np.ndarray, np.ndarray]],
           Tuple[np.ndarray, np.ndarray]]:
    """
    Split each country's price series into train / val / test sequences.

    Returns
    -------
    train_parts : {country: (X_train, y_train)}
    val_parts   : {country: (X_val,   y_val)}
    pooled_test : (X_test, y_test) — concatenated across all countries
    """
    train_parts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    val_parts:   Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    test_seqs_X, test_seqs_y = [], []

    for country, p in prices.items():
        n = len(p)
        t1 = int(n * train_frac)
        t2 = int(n * (train_frac + val_frac))

        Xtr, ytr = make_energy_sequences(p[:t1],      lookback, horizon, mean, std)
        Xv,  yv  = make_energy_sequences(p[t1:t2],    lookback, horizon, mean, std)
        Xte, yte = make_energy_sequences(p[t2:],       lookback, horizon, mean, std)

        train_parts[country] = (Xtr, ytr)
        val_parts[country]   = (Xv,  yv)
        test_seqs_X.append(Xte)
        test_seqs_y.append(yte)

    pooled_test = (
        np.concatenate(test_seqs_X, axis=0),
        np.concatenate(test_seqs_y, axis=0),
    )
    return train_parts, val_parts, pooled_test

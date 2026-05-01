"""
Dataset loading and client partitioning for BWA-FL experiments.

HAR  — UCI HAR dataset, downloaded automatically on first run.
FEMNIST — torchvision EMNIST (Balanced split, 47 classes) used as a
          practical proxy for LEAF FEMNIST; writer-level heterogeneity
          is reproduced via Dirichlet partitioning (alpha=0.5).
"""

import io
import os
import zipfile
from typing import List, Tuple

import numpy as np
import requests
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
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


# ── FEMNIST (torchvision EMNIST proxy) ────────────────────────────────────────

def load_femnist(data_dir: str):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.EMNIST(data_dir, split="balanced", train=True,  download=True, transform=tf)
    test_ds  = datasets.EMNIST(data_dir, split="balanced", train=False, download=True, transform=tf)
    return train_ds, test_ds


def partition_femnist_dirichlet(
    dataset, num_clients: int, alpha: float, seed: int
) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    client_idx: List[List[int]] = [[] for _ in range(num_clients)]
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        counts = (proportions * len(idx)).astype(int)
        counts[-1] = len(idx) - counts[:-1].sum()
        start = 0
        for cid, cnt in enumerate(counts):
            client_idx[cid].extend(idx[start : start + cnt].tolist())
            start += cnt
    return client_idx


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

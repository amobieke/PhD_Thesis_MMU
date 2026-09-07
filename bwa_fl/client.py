"""
Flower NumPyClient for BWA-FL.

All state that persists across rounds (battery levels, quality scores)
lives in the Strategy on the server side.  The client is stateless:
each call to client_fn constructs a fresh BWAFLClient.
"""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import flwr as fl
from flwr.common import NDArrays, Scalar

from config import CFG
from datasets import make_dataloader, make_regression_dataloader
from models import get_model


# ── Training / evaluation utilities ──────────────────────────────────────────

def _is_regression(dataset: str) -> bool:
    return dataset == "ENERGY"


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    regression: bool = False,
) -> None:
    criterion = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    model.train()
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        criterion(model(X), y).backward()
        optimizer.step()


def evaluate_model(
    model: nn.Module, loader, device: torch.device, regression: bool = False
) -> Tuple[float, float]:
    """
    Classification: return (cross-entropy loss, accuracy).
    Regression:     return (MSE loss, MAE).  MAE plays the role of 'accuracy'
                    throughout the pipeline (higher quality = lower MAE → inverted
                    by the strategy's quality scoring, same as val_loss).
    """
    model.eval()
    total_loss, total_mae, total = 0.0, 0.0, 0
    criterion = nn.MSELoss(reduction="sum") if regression else nn.CrossEntropyLoss(reduction="sum")
    correct = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            preds = model(X)
            total_loss += criterion(preds, y).item()
            if regression:
                total_mae += torch.abs(preds - y).sum().item()
            else:
                correct += (preds.argmax(dim=1) == y).sum().item()
            total += len(y)
    n = max(total, 1)
    if regression:
        return total_loss / n, total_mae / (n * y.shape[-1])   # MSE, MAE per step
    return total_loss / n, correct / n


# ── Flower client ─────────────────────────────────────────────────────────────

class BWAFLClient(fl.client.NumPyClient):
    """
    Stateless Flower client.

    fit()      — trains for LOCAL_EPOCHS and returns updated parameters
                 plus val_loss (used by the server for quality scoring).
    evaluate() — evaluates the global model on the local reference split.
    """

    def __init__(
        self,
        cid: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        dataset: str,
    ):
        self.cid = cid
        self.X_train, self.y_train = X_train, y_train
        self.X_val,   self.y_val   = X_val,   y_val
        self.dataset = dataset
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model   = get_model(dataset).to(self.device)

    # ── Flower interface ──────────────────────────────────────────────────────

    def get_parameters(self, config: Dict) -> NDArrays:
        return [p.detach().cpu().numpy() for p in self.model.parameters()]

    def set_parameters(self, parameters: NDArrays) -> None:
        for param, arr in zip(self.model.parameters(), parameters):
            param.data = torch.tensor(arr, dtype=torch.float32).to(self.device)

    def _make_loader(self, X, y, batch_size, shuffle):
        reg = _is_regression(self.dataset)
        if reg:
            return make_regression_dataloader(X, y, batch_size, shuffle)
        return make_dataloader(X, y, batch_size, shuffle)

    def fit(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        self.set_parameters(parameters)
        reg = _is_regression(self.dataset)
        train_loader = self._make_loader(self.X_train, self.y_train, CFG.BATCH_SIZE, shuffle=True)
        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=CFG.LEARNING_RATE, momentum=CFG.MOMENTUM
        )
        for _ in range(CFG.LOCAL_EPOCHS):
            train_one_epoch(self.model, train_loader, optimizer, self.device, regression=reg)

        val_loader = self._make_loader(self.X_val, self.y_val, 256, shuffle=False)
        val_loss, _ = evaluate_model(self.model, val_loader, self.device, regression=reg)

        return (
            self.get_parameters(config),
            len(self.y_train),
            {"val_loss": float(val_loss), "cid": str(self.cid)},
        )

    def evaluate(
        self, parameters: NDArrays, config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        self.set_parameters(parameters)
        reg = _is_regression(self.dataset)
        val_loader = self._make_loader(self.X_val, self.y_val, 256, shuffle=False)
        loss, metric = evaluate_model(self.model, val_loader, self.device, regression=reg)
        key = "mae" if reg else "accuracy"
        return float(loss), len(self.y_val), {key: float(metric)}

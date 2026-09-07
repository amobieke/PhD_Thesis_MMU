import torch
import torch.nn as nn
import torch.nn.functional as F


class HARCNN(nn.Module):
    """1D CNN for HAR — 3 conv layers [128, 64, 32] + FC classifier."""

    def __init__(self, num_classes: int = 6, in_channels: int = 9):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 128, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(64, 32, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(32 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)



class EnergyLSTM(nn.Module):
    """
    2-layer LSTM for 24 h ahead electricity price forecasting.

    Input  : (batch, lookback)     — normalised hourly price history
    Output : (batch, horizon)      — normalised price forecasts
    """

    def __init__(self, lookback: int = 168, hidden: int = 64, horizon: int = 24):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.fc   = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)          # (batch, lookback, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])  # (batch, horizon)


def get_model(dataset: str) -> nn.Module:
    if dataset == "HAR":
        return HARCNN()
    if dataset == "ENERGY":
        return EnergyLSTM()
    raise ValueError(f"Unknown dataset: {dataset}")

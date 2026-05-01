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


class FEMNISTCNN(nn.Module):
    """Standard LEAF CNN for FEMNIST — 2 conv + 2 FC layers."""

    def __init__(self, num_classes: int = 47):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 2048)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def get_model(dataset: str) -> nn.Module:
    if dataset == "HAR":
        return HARCNN()
    if dataset == "FEMNIST":
        return FEMNISTCNN()
    raise ValueError(f"Unknown dataset: {dataset}")

import torch.nn as nn


class LSTMRegressor(nn.Module):
    """Stacked LSTM; the last hidden state feeds a small regression head."""

    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):                      # x: (batch, W, n_features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class CNN1DRegressor(nn.Module):
    """Two 1D convolutions over time, global average pooling, regression head."""

    def __init__(self, n_features, channels=64, kernel=3, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding="same"), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding="same"), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(channels, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                      # x: (batch, W, n_features)
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)
"""Deep-learning regressors (PyTorch) used in the model comparison.

Three architectures are provided:
  * MLP  - feedforward network over the same engineered tabular features
           used by the classic ML models.
  * LSTM - recurrent network reading a sliding window of recent days.
  * GRU  - recurrent network reading the same sliding window.

`TorchRegressor` wraps all three behind a scikit-learn-style fit/predict
interface (with internal feature scaling and a chronological validation
split for early stopping) so the training loop can run all eight models
through one uniform code path.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int = RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLPNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RecurrentNet(nn.Module):
    def __init__(self, n_features: int, cell: str = "lstm", hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        last_step = out[:, -1, :]
        return self.head(last_step).squeeze(-1)


class TorchRegressor:
    """Uniform fit/predict wrapper around the torch nn.Module architectures.

    `kind` selects the architecture: "mlp" expects 2-D input (n_samples,
    n_features); "lstm"/"gru" expect 3-D input (n_samples, window, n_features).
    Targets are standardised internally (helps optimisation / early stopping)
    and predictions are mapped back to the original revenue scale.
    """

    def __init__(self, kind: str, n_features: int, epochs: int = 200, lr: float = 1e-3,
                 batch_size: int = 32, patience: int = 20, val_fraction: float = 0.15):
        self.kind = kind
        self.n_features = n_features
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.val_fraction = val_fraction
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.model = None

    def _build_model(self):
        if self.kind == "mlp":
            return MLPNet(self.n_features)
        if self.kind in ("lstm", "gru"):
            return RecurrentNet(self.n_features, cell=self.kind)
        raise ValueError(f"Unknown model kind: {self.kind}")

    def _scale_X(self, X, fit=False):
        flat = X.reshape(-1, X.shape[-1])
        flat = self.x_scaler.fit_transform(flat) if fit else self.x_scaler.transform(flat)
        return flat.reshape(X.shape)

    def fit(self, X, y):
        _set_seed()
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        n_val = max(1, int(round(len(X) * self.val_fraction)))
        n_train = len(X) - n_val
        X_train, X_val = X[:n_train], X[n_train:]
        y_train, y_val = y[:n_train], y[n_train:]

        X_train_s = self._scale_X(X_train, fit=True)
        X_val_s = self._scale_X(X_val, fit=False)
        y_train_s = self.y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_val_s = self.y_scaler.transform(y_val.reshape(-1, 1)).ravel()

        self.model = self._build_model().to(DEVICE)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        Xt = torch.tensor(X_train_s, dtype=torch.float32, device=DEVICE)
        yt = torch.tensor(y_train_s, dtype=torch.float32, device=DEVICE)
        Xv = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        yv = torch.tensor(y_val_s, dtype=torch.float32, device=DEVICE)

        best_val = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for _epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(Xt))
            for start in range(0, len(Xt), self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                pred = self.model(Xt[idx])
                loss = loss_fn(pred, yt[idx])
                loss.backward()
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model(Xv), yv).item()

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        X_s = self._scale_X(X, fit=False)
        self.model.eval()
        with torch.no_grad():
            Xt = torch.tensor(X_s, dtype=torch.float32, device=DEVICE)
            pred_s = self.model(Xt).cpu().numpy()
        return self.y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()


def build_mlp(n_features: int):
    return TorchRegressor("mlp", n_features)


def build_lstm(n_features: int):
    return TorchRegressor("lstm", n_features)


def build_gru(n_features: int):
    return TorchRegressor("gru", n_features)


DL_MODEL_FACTORIES = {
    "MLP": build_mlp,
    "LSTM": build_lstm,
    "GRU": build_gru,
}

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def predict(model, X, device, y_scale=1.0, batch_size=1024):
    """Predict in batches and return RUL in cycles."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out) * y_scale


def train_model(model, X_tr, y_tr, X_va, y_va, *, y_scale, epochs=100, lr=1e-3,
                batch_size=256, patience=10, weight_decay=0.0, seed=0, device=None):
    """Train with MSE on targets scaled by `y_scale`; early-stop on validation RMSE
    (in cycles) and restore the best weights."""
    device = device or get_device()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=patience // 2)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy((y_tr / y_scale).astype("float32")))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    history = {"train_rmse": [], "val_rmse": []}
    best_rmse, best_state, best_epoch, wait = float("inf"), None, 0, 0
    start = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        sq_err = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sq_err += loss.item() * len(xb)

        train_rmse = float(np.sqrt(sq_err / len(X_tr)) * y_scale)   # with dropout active
        val_rmse = float(np.sqrt(np.mean((predict(model, X_va, device, y_scale) - y_va) ** 2)))
        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        sched.step(val_rmse)

        if val_rmse < best_rmse:
            best_rmse, best_epoch, wait = val_rmse, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, {"best_epoch": best_epoch, "best_val_rmse": best_rmse,
                            "train_time_s": time.perf_counter() - start}
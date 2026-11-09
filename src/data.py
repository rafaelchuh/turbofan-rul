from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

COLS = (["unit", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"s_{i}" for i in range(1, 22)])


def load_fd001(data_dir: Path):
    """Load FD001 train, test and ground-truth RUL files."""
    train = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=COLS)
    test = pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None, names=["rul"])
    rul["unit"] = range(1, len(rul) + 1)
    return train, test, rul


from pathlib import Path

import pandas as pd

COLS = (["unit", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"s_{i}" for i in range(1, 22)])

# Selected in EDA (notebooks/01_eda.ipynb, Sections 3.2-3.3)
SELECTED_FEATURES = [
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11",
    "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21",
]


def load_fd001(data_dir: Path):
    """Load FD001 train, test and ground-truth RUL files."""
    train = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=COLS)
    test = pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None, names=["rul"])
    rul["unit"] = range(1, len(rul) + 1)
    return train, test, rul

def add_rul(df):
    """Add the raw RUL label: cycles remaining until the unit's last recorded cycle."""
    df = df.copy()
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def split_by_unit(df, val_size=0.2, seed=42):
    """Split run-to-failure data into train/validation sets by whole engines."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(df, groups=df["unit"]))
    tr, va = df.iloc[tr_idx].copy(), df.iloc[va_idx].copy()
    assert set(tr["unit"]).isdisjoint(set(va["unit"])), "Unit leakage between splits"
    return tr, va


def fit_scaler(df, features):
    """Fit a StandardScaler on the training split only."""
    return StandardScaler().fit(df[features])


def apply_scaler(df, scaler, features):
    df = df.copy()
    df[features] = scaler.transform(df[features])
    return df


def make_windows(df, features, W, cap=None):
    """All sliding windows within each unit. Label = RUL at the window's last cycle,
    optionally clipped at `cap` (piecewise-linear target)."""
    X, y = [], []
    for _, g in df.groupby("unit"):
        a = g[features].to_numpy(dtype="float32")
        r = g["rul"].to_numpy(dtype="float32")
        for end in range(W, len(g) + 1):
            X.append(a[end - W:end])
            y.append(r[end - 1])
    y = np.array(y, dtype="float32")
    if cap is not None:
        y = np.minimum(y, cap)
    return np.stack(X), y


def make_last_windows(df, features, W):
    """Last window of each unit (official test protocol). Returns X and unit ids."""
    X, units = [], []
    for u, g in df.groupby("unit"):
        a = g[features].to_numpy(dtype="float32")
        if len(a) < W:
            raise ValueError(f"Unit {u} has {len(a)} cycles, fewer than W={W}")
        X.append(a[-W:])
        units.append(u)
    return np.stack(X), np.array(units)


def make_truncated_windows(df, features, W, n_cuts=5, seed=0, min_end=None, cut_lengths=None):
    """Mimic the test protocol on validation engines and keep the last window before
    each cut. Label = true (uncapped) RUL.
    - cut_lengths=None: cut points drawn uniformly from [min_end, engine life].
    - cut_lengths given: cut points sampled from these observed lengths (e.g. the
      test trajectory lengths, which are inputs, not labels)."""
    min_end = W if min_end is None else min_end
    assert min_end >= W
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _, g in df.groupby("unit"):
        a = g[features].to_numpy(dtype="float32")
        r = g["rul"].to_numpy(dtype="float32")
        n = len(g)
        if cut_lengths is None:
            ends = rng.integers(min_end, n + 1, size=n_cuts)
        else:
            pool = cut_lengths[(cut_lengths >= min_end) & (cut_lengths <= n)]
            ends = rng.choice(pool, size=n_cuts, replace=True)
        for end in ends:
            X.append(a[end - W:end])
            y.append(r[end - 1])
    return np.stack(X), np.array(y, dtype="float32")
from pathlib import Path

import pandas as pd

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
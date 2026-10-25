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
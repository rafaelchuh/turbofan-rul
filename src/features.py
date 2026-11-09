import numpy as np
import pandas as pd


def window_features(X, feature_names):
    """Flatten (n, W, f) windows into per-sensor statistics for tree models."""
    t = np.arange(X.shape[1])
    feats = {}
    for j, name in enumerate(feature_names):
        s = X[:, :, j]
        feats[f"{name}_mean"] = s.mean(axis=1)
        feats[f"{name}_std"] = s.std(axis=1)
        feats[f"{name}_min"] = s.min(axis=1)
        feats[f"{name}_max"] = s.max(axis=1)
        feats[f"{name}_last"] = s[:, -1]
        feats[f"{name}_slope"] = np.polyfit(t, s.T, 1)[0]
    return pd.DataFrame(feats)
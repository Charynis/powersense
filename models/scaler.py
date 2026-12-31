"""Store a fitted StandardScaler as plain numbers inside a .pt bundle.

A .pkl file can run any code when it is loaded, so scalers that travel over the
network are saved this way instead. torch.load(weights_only=True) reads it.
"""

from typing import Any, Dict, List

import numpy as np
from sklearn.preprocessing import StandardScaler


def scaler_to_dict(scaler: StandardScaler) -> Dict[str, List[float]]:
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}


def scaler_from_dict(data: Dict[str, Any]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(data["mean"], dtype=float)
    scaler.scale_ = np.asarray(data["scale"], dtype=float)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)
    return scaler

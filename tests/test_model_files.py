"""A .pt file must be complete on its own, with no .pkl beside it."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from models.scaler import scaler_from_dict, scaler_to_dict

DATA = np.random.default_rng(0).normal([230, 5, 0], [3, 1, 0], size=(50, 3))


def test_scaler_survives_the_round_trip():
    fitted = StandardScaler().fit(DATA)
    assert np.allclose(scaler_from_dict(scaler_to_dict(fitted)).transform(DATA), fitted.transform(DATA))


def test_models_load_from_pt_alone(tmp_path):
    torch = pytest.importorskip("torch")
    from models.anomaly import AnomalyDetector, _AutoEncoder
    from models.forecast import EnergyForecaster, _BiLSTMForecaster

    scaler = scaler_to_dict(StandardScaler().fit(DATA))
    torch.save({"state_dict": _AutoEncoder(3).state_dict(), "features": ["voltage", "current", "active_power"],
                "input_dim": 3, "threshold": 0.5, "scaler": scaler}, tmp_path / "anomaly_d.pt")
    torch.save({"state_dict": _BiLSTMForecaster().state_dict(), "scaler": scaler}, tmp_path / "forecast_d.pt")

    a, f = AnomalyDetector("d", str(tmp_path)), EnergyForecaster("d", str(tmp_path))
    assert a.predict({"voltage": 230, "current": 5})["backend"] == "autoencoder"
    assert f.predict_24h([])["backend"] == "bilstm"


def test_pt_with_hidden_code_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    from models.anomaly import AnomalyDetector

    class Evil:
        def __reduce__(self):
            return (open, (str(tmp_path / "owned"), "w"))

    torch.save({"state_dict": {}, "x": Evil()}, tmp_path / "anomaly_d.pt")
    assert not AnomalyDetector("d", str(tmp_path)).is_trained()
    assert not (tmp_path / "owned").exists()

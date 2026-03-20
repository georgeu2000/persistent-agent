import numpy as np
import pandas as pd
import pytest
from solvers.models import MODEL_REGISTRY
from solvers.solve import build_model, get_probabilities

N_ROWS = 200
N_FEATURES = 19


@pytest.fixture(scope="session")
def dummy_data():
    rng = np.random.RandomState(42)
    columns = [f"f{i}" for i in range(N_FEATURES)]
    X = pd.DataFrame(rng.randn(N_ROWS, N_FEATURES).astype(np.float32), columns=columns)
    y = rng.randint(0, 2, size=N_ROWS)
    return X, y


@pytest.mark.parametrize("model_name", sorted(MODEL_REGISTRY.keys()))
def test_model_sanity(model_name, dummy_data):
    X, y = dummy_data

    config = {"model": model_name}
    if model_name == "mlp":
        config["max_iter"] = 2000
    model = build_model(config)
    model.fit(X, y)
    probs = get_probabilities(model, X)

    assert probs.shape == (N_ROWS,), f"Expected shape ({N_ROWS},), got {probs.shape}"
    assert np.all(probs >= 0) and np.all(probs <= 1), (
        f"Probabilities out of [0,1]: min={probs.min()}, max={probs.max()}"
    )

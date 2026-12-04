import pytest
import numpy as np
import pandas as pd
from deepcausality import (
    CausalityTest,
    ConditionalCausalityTest,
    PanelCausalityTest,
    ConditionalPanelCausalityTest,
)
from deepcausality.utils import prepare_data, prepare_sequential_data, block_permutation, benjamini_hochberg


def test_dimensions_and_validation():
    y, x, z = np.random.randn(100), np.random.randn(100, 2), np.random.randn(100, 1)
    X_f, X_r, y_t = prepare_data(y, x, lag=2, z=z)
    assert X_f.shape == (98, 8) and X_r.shape == (98, 4) and y_t.shape == (98,)
    X_fs, X_rs, _ = prepare_sequential_data(y, x, lag=2, z=z)
    assert X_fs.shape == (98, 2, 4) and X_rs.shape == (98, 2, 2)
    with pytest.raises(ValueError):
        prepare_data(np.random.randn(100, 2), x, lag=2)


def test_bootstraps_and_fdr():
    rng = np.random.default_rng(123)
    arr = np.arange(60, dtype=np.float32).reshape(-1, 1)
    assert block_permutation(arr, rng=rng, lag=2, bootstrap_type="circular").shape == arr.shape
    assert block_permutation(arr, block_size=5, rng=rng, bootstrap_type="stationary").shape == arr.shape
    assert np.allclose(benjamini_hochberg([0.001, 0.04, 0.5]), [0.003, 0.06, 0.5])


def test_bivariate_autolag_and_bidirectional():
    rng = np.random.default_rng(42)
    n = 260
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.35 * y[t - 1] + 0.6 * (x[t - 1] ** 2) + rng.normal(0, 0.05)
    bi = CausalityTest(random_state=42).bidirectional_test(
        y=y, x=x, lag="auto", max_lag=3, model_type="hist_gradient_boosting", max_iter=35, n_permutations=29, random_state=7
    )
    assert bi["relationship"] == "x_causes_y"


def test_calibrated_conditional_residual_and_knn():
    rng = np.random.default_rng(42)
    n = 240
    z, x, y = rng.normal(size=n), np.zeros(n), np.zeros(n)
    for t in range(2, n):
        x[t] = 1.4 * np.tanh(z[t - 1]) + rng.normal(0, 0.25)
        y[t] = 0.35 * y[t - 1] + 0.85 * np.tanh(z[t - 1] ** 2) + rng.normal(0, 0.15)
    for mode in ["residual", "knn"]:
        res = ConditionalCausalityTest(random_state=42).run_test(
            y, x, z=z, lag=2, model_type="kernel_ridge", conditional_null=mode, n_permutations=29
        )
        assert res["conditional_null"] == mode
        assert res["is_causal"] is False
    df = pd.DataFrame({"x": x, "y": y, "z": z})
    net = CausalityTest(random_state=42).causality_network(df, lag=2, model_type="random_forest", n_estimators=40, n_permutations=29)
    assert len(net) == 6 and "p_value_fdr" in net.columns


def test_unbalanced_panel_conditional_modes():
    rng = np.random.default_rng(123)
    rows = []
    for i, t_len in enumerate([50, 65, 55, 70, 60, 48]):
        alpha_i = (i - 2.5) * 2.0
        x_i, z_i, y_i = rng.normal(size=t_len), rng.normal(size=t_len), np.full(t_len, alpha_i)
        for t in range(2, t_len):
            y_i[t] = alpha_i + 0.3 * (y_i[t - 1] - alpha_i) + 0.65 * (x_i[t - 1] ** 2) + 0.25 * z_i[t - 1] + rng.normal(0, 0.05)
        rows.append(pd.DataFrame({"entity": f"firm_{i}", "time": np.arange(t_len), "y": y_i, "x": x_i, "z": z_i}))
    df = pd.concat(rows, ignore_index=True)
    for mode in ["residual", "knn"]:
        res = ConditionalPanelCausalityTest(random_state=42).run_test(
            y=df["y"], x=df["x"], z=df["z"], entity_id=df["entity"], time=df["time"],
            lag=2, model_type="hist_gradient_boosting", max_iter=35, conditional_null=mode,
            entity_effects="demean", weighting="entity_equal", n_permutations=29
        )
        assert res["is_causal"] is True and res["conditional_null"] == mode


def test_dl_models_if_tensorflow_installed():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(7)
    n = 140
    x, y = rng.normal(size=n) * 50.0, np.zeros(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t - 1] + 0.002 * (x[t - 1] ** 2) + rng.normal(0, 0.1)
    eng = CausalityTest(random_state=7)
    for mtype in ["res_mlp", "cnn_lstm"]:
        res = eng.run_test(y, x, lag=2, model_type=mtype, n_permutations=2, epochs=3, hidden_units=16, alpha=0.5)
        assert 0.0 < res["p_value"] <= 1.0

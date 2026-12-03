import pytest
import numpy as np
import pandas as pd
from deepcausality import (
    CausalityTest,
    ConditionalCausalityTest,
    PanelCausalityTest,
    ConditionalPanelCausalityTest,
)
from deepcausality.utils import (
    prepare_data,
    prepare_sequential_data,
    block_permutation,
    benjamini_hochberg,
)


def test_dimensions_and_validation():
    y = np.random.randn(100)
    x = np.random.randn(100, 2)
    z = np.random.randn(100, 1)

    X_f, X_r, y_t = prepare_data(y, x, lag=2, z=z)
    assert X_f.shape == (98, 8)
    assert X_r.shape == (98, 4)
    assert y_t.shape == (98,)

    X_fs, X_rs, y_ts = prepare_sequential_data(y, x, lag=2, z=z)
    assert X_fs.shape == (98, 2, 4)
    assert X_rs.shape == (98, 2, 2)
    assert y_ts.shape == (98,)

    with pytest.raises(ValueError):
        prepare_data(np.random.randn(100, 2), x, lag=2)


def test_bootstraps_and_fdr():
    rng = np.random.default_rng(123)
    arr = np.arange(60, dtype=np.float32).reshape(-1, 1)
    p_circ = block_permutation(arr, block_size=None, rng=rng, lag=2, bootstrap_type="circular")
    p_stat = block_permutation(arr, block_size=5, rng=rng, bootstrap_type="stationary")
    assert p_circ.shape == arr.shape
    assert p_stat.shape == arr.shape

    adj = benjamini_hochberg([0.001, 0.04, 0.5])
    assert np.allclose(adj, [0.003, 0.06, 0.5])


def test_bivariate_autolag_and_bidirectional():
    rng = np.random.default_rng(42)
    n = 260
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.35 * y[t - 1] + 0.6 * (x[t - 1] ** 2) + rng.normal(0, 0.05)

    engine = CausalityTest(random_state=42)
    bi = engine.bidirectional_test(
        y=y, x=x, lag="auto", max_lag=3, model_type="hist_gradient_boosting", n_permutations=29, random_state=7
    )
    assert bi["x_to_y"]["is_causal"] is True
    assert bi["y_to_x"]["is_causal"] is False
    assert bi["relationship"] == "x_causes_y"


def test_conditional_and_network():
    rng = np.random.default_rng(42)
    n = 220
    z = rng.normal(size=n)
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(2, n):
        x[t] = 0.7 * z[t - 1] + rng.normal(0, 0.1)
        y[t] = 0.3 * y[t - 1] + 0.8 * (z[t - 1] ** 2) + rng.normal(0, 0.08)

    cond = ConditionalCausalityTest(random_state=42)
    with pytest.raises(ValueError):
        cond.run_test(y, x, z=None, lag=2, model_type="random_forest", n_permutations=9)
    res = cond.run_test(y, x, z=z, lag=2, model_type="extra_trees", n_permutations=29)
    assert res["is_causal"] is False

    df = pd.DataFrame({"x": x, "y": y, "z": z})
    net = CausalityTest(random_state=42).causality_network(
        df, lag=2, model_type="random_forest", n_permutations=29
    )
    assert len(net) == 6
    assert "p_value_fdr" in net.columns


def test_unbalanced_panel_causality_and_weighting():
    rng = np.random.default_rng(123)
    rows = []
    for i, t_len in enumerate([50, 65, 55, 70, 60, 48]):  # unbalanced panel
        alpha_i = (i - 2.5) * 2.0
        x_i = rng.normal(size=t_len)
        z_i = rng.normal(size=t_len)
        y_i = np.full(t_len, alpha_i)
        for t in range(2, t_len):
            y_i[t] = (
                alpha_i + 0.3 * (y_i[t - 1] - alpha_i) + 0.6 * (x_i[t - 1] ** 2)
                + 0.25 * z_i[t - 1] + rng.normal(0, 0.05)
            )
        rows.append(pd.DataFrame({
            "entity": f"firm_{i}", "time": np.arange(t_len), "y": y_i, "x": x_i, "z": z_i
        }))
    df = pd.concat(rows, ignore_index=True)

    p_eng = PanelCausalityTest(random_state=42)
    res = p_eng.run_test(
        y=df["y"], x=df["x"], entity_id=df["entity"], time=df["time"],
        lag="auto", max_lag=3, model_type="hist_gradient_boosting",
        entity_effects="demean", weighting="entity_equal", bootstrap_type="stationary", n_permutations=29
    )
    assert res["n_entities"] == 6
    assert res["is_causal"] is True
    assert res["entity_improved_ratio"] > 0.5

    cp_eng = ConditionalPanelCausalityTest(random_state=42)
    res_cp = cp_eng.run_test(
        y=df["y"], x=df["x"], z=df["z"], entity_id=df["entity"], time=df["time"],
        lag=2, model_type="gradient_boosting", entity_effects="dummies", n_permutations=29
    )
    assert res_cp["is_causal"] is True


def test_dl_models_if_tensorflow_installed():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(7)
    n = 140
    x = rng.normal(size=n) * 100.0
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t - 1] + 0.001 * (x[t - 1] ** 2) + rng.normal(0, 0.1)

    eng = CausalityTest(random_state=7)
    for mtype in ["res_mlp", "cnn_lstm"]:
        res = eng.run_test(y, x, lag=2, model_type=mtype, n_permutations=2, epochs=3, hidden_units=16, alpha=0.5)
        assert 0.0 < res["p_value"] <= 1.0

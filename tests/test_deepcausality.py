import os
import pytest
import numpy as np
import pandas as pd
from deepcausality import (
    CausalityTest,
    ConditionalCausalityTest,
    PanelCausalityTest,
    ConditionalPanelCausalityTest,
    plot_causality_result,
    plot_causality_network,
    plot_bidirectional_comparison,
    plot_panel_comparison,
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


def test_precision_validation_and_permutation_resolution():
    from deepcausality.utils import to_2d_array

    values = np.array([1.0, 1.0 + 1e-10, 1.0 + 2e-10], dtype=np.float64)
    assert to_2d_array(values).dtype == np.float64
    assert to_2d_array(values, dtype=np.float32).dtype == np.float32

    engine = CausalityTest(random_state=9)
    rng = np.random.default_rng(9)
    x = rng.normal(size=120)
    y = np.roll(x, 1) + rng.normal(scale=0.2, size=120)
    with pytest.raises(ValueError, match="minimum attainable p-value"):
        engine.run_test(y, x, lag=1, model_type="hist_gradient_boosting", n_permutations=9)
    with pytest.raises(ValueError, match="constant"):
        engine.run_test(y, np.ones_like(x), lag=1, model_type="hist_gradient_boosting", n_permutations=29)
    with pytest.raises(ValueError, match="Target y is constant"):
        engine.run_test(np.ones_like(y), x, lag=1, model_type="hist_gradient_boosting", n_permutations=29)
    with pytest.raises(ValueError, match="Unsupported parameters"):
        engine.run_test(y, x, lag=1, model_type="hist_gradient_boosting", n_permutations=29, typo_parameter=1)


def test_sequential_and_parallel_permutations_are_identical():
    rng = np.random.default_rng(1234)
    n = 190
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t - 1] + 0.5 * x[t - 1] ** 2 + rng.normal(scale=0.2)

    engine = CausalityTest(random_state=2026)
    common = dict(
        y=y, x=x, lag=2, model_type="hist_gradient_boosting",
        max_iter=25, n_permutations=21, test_size=0.2, random_state=77,
    )
    serial = engine.run_test(**common, n_jobs_perm=1)
    parallel = engine.run_test(**common, n_jobs_perm=2)
    assert serial["null_distribution"] == pytest.approx(parallel["null_distribution"], abs=0.0, rel=0.0)
    assert serial["p_value"] == parallel["p_value"]
    assert serial["observed_statistic"] == pytest.approx(parallel["observed_statistic"], abs=0.0, rel=0.0)


def test_network_pair_limit_fails_before_estimation():
    engine = CausalityTest(random_state=1)
    frame = pd.DataFrame({"a": np.arange(30), "b": np.arange(30) ** 2, "c": np.arange(30) ** 3})
    with pytest.raises(ValueError, match="exceeding max_pairs"):
        engine.causality_network(frame, max_pairs=2)


def test_parallel_ml_effect_sizes_and_plots(tmp_path):
    rng = np.random.default_rng(42)
    n = 260
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.35 * y[t - 1] + 0.6 * (x[t - 1] ** 2) + rng.normal(0, 0.05)

    eng = CausalityTest(random_state=42)
    bi = eng.bidirectional_test(
        y=y, x=x, lag="auto", max_lag=3, model_type="hist_gradient_boosting",
        max_iter=35, n_permutations=29, n_jobs_perm=2, random_state=7,
    )
    assert bi["relationship"] == "x_causes_y"
    rxy = bi["x_to_y"]
    assert rxy["partial_r2"] > 0.0 and rxy["transfer_entropy_nats"] > 0.0 and rxy["cohens_f2"] > 0.0

    p1 = tmp_path / "res.png"
    p2 = tmp_path / "bi.png"
    plot_causality_result(rxy, save_path=str(p1), show=False)
    plot_bidirectional_comparison(bi, save_path=str(p2), show=False)
    assert p1.exists() and p2.exists()


def test_conditional_kr_alpha_and_network(tmp_path):
    rng = np.random.default_rng(42)
    n = 220
    z, x, y = rng.normal(size=n), np.zeros(n), np.zeros(n)
    for t in range(2, n):
        x[t] = 1.4 * np.tanh(z[t - 1]) + rng.normal(0, 0.25)
        y[t] = 0.35 * y[t - 1] + 0.85 * np.tanh(z[t - 1] ** 2) + rng.normal(0, 0.15)

    eng = ConditionalCausalityTest(random_state=42)
    with pytest.raises(ValueError):
        eng.run_test(y, x, z=z, lag=2, model_type="kernel_ridge", alpha=1.0, n_permutations=9)

    for mode in ["residual", "knn"]:
        res = eng.run_test(y, x, z=z, lag=2, model_type="kernel_ridge", kr_alpha=0.5, conditional_null=mode, n_permutations=29)
        assert res["conditional_null"] == mode and res["is_causal"] is False

    df = pd.DataFrame({"x": x, "y": y, "z": z})
    net = CausalityTest(random_state=42).causality_network(df, lag=2, model_type="random_forest", n_estimators=40, n_permutations=29)
    assert len(net) == 6 and "transfer_entropy_bits" in net.columns
    p_net = tmp_path / "net.png"
    plot_causality_network(net, save_path=str(p_net), show=False)
    assert p_net.exists()


def test_panel_parallel_and_plotting(tmp_path):
    rng = np.random.default_rng(123)
    rows = []
    for i, t_len in enumerate([50, 65, 55, 70, 60, 48]):
        alpha_i = (i - 2.5) * 2.0
        x_i, z_i, y_i = rng.normal(size=t_len), rng.normal(size=t_len), np.full(t_len, alpha_i)
        for t in range(2, t_len):
            y_i[t] = alpha_i + 0.3 * (y_i[t - 1] - alpha_i) + 0.65 * (x_i[t - 1] ** 2) + 0.25 * z_i[t - 1] + rng.normal(0, 0.05)
        rows.append(pd.DataFrame({"entity": f"firm_{i}", "time": np.arange(t_len), "y": y_i, "x": x_i, "z": z_i}))
    df = pd.concat(rows, ignore_index=True)

    res_list = []
    for m in ["hist_gradient_boosting", "extra_trees"]:
        kw = {"max_iter": 35} if m == "hist_gradient_boosting" else {"n_estimators": 40}
        res = ConditionalPanelCausalityTest(random_state=42).run_test(
            y=df["y"], x=df["x"], z=df["z"], entity_id=df["entity"], time=df["time"],
            lag=2, model_type=m, conditional_null="residual", entity_effects="demean",
            weighting="entity_equal", n_permutations=29, n_jobs_perm=2, **kw,
        )
        assert res["is_causal"] is True and res["transfer_entropy_nats"] > 0.0
        res_list.append(res)

    p_pan = tmp_path / "panel.png"
    plot_panel_comparison(res_list, save_path=str(p_pan), show=False)
    assert p_pan.exists()


def test_dl_warm_start_if_tensorflow_installed():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(7)
    n = 140
    x, y = rng.normal(size=n) * 50.0, np.zeros(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t - 1] + 0.002 * (x[t - 1] ** 2) + rng.normal(0, 0.1)
    eng = CausalityTest(random_state=7)
    res = eng.run_test(y, x, lag=2, model_type="res_mlp", n_permutations=3, epochs=4, hidden_units=16, warm_start=True, warm_start_epochs=2, alpha=0.5)
    assert 0.0 < res["p_value"] <= 1.0

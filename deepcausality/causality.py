import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from .utils import (
    prepare_data,
    prepare_sequential_data,
    block_permutation,
    to_2d_array,
    split_panel_entities,
    attach_panel_conditional_residuals,
    build_panel_matrices,
    fit_conditional_residualizer,
    sample_residual_conditional_x,
    build_knn_plan,
    sample_knn_permutation,
    apply_knn_x_swap,
    benjamini_hochberg,
)
from .models import (
    DL_MODELS, SEQ_MODELS, create_model, fit_model, predict_model,
    clean_backend, validate_model_kwargs,
)


def _validate_test_configuration(alpha, n_permutations, test_size, n_jobs_perm):
    """Validate test design and attainable Monte Carlo p-value resolution."""
    if isinstance(alpha, bool) or not np.isfinite(alpha) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or int(n_permutations) < 1:
        raise ValueError("n_permutations must be a positive integer.")
    n_permutations = int(n_permutations)
    p_value_floor = 1.0 / (n_permutations + 1.0)
    if p_value_floor >= alpha:
        raise ValueError(
            f"n_permutations={n_permutations} gives a minimum attainable p-value "
            f"of {p_value_floor:.6g}, which is not below alpha={alpha}. "
            "Increase n_permutations or choose a larger alpha."
        )
    if not np.isfinite(test_size) or not 0.0 < float(test_size) < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")
    if isinstance(n_jobs_perm, bool) or not isinstance(n_jobs_perm, (int, np.integer)) or n_jobs_perm == 0:
        raise ValueError("n_jobs_perm must be a non-zero integer (use -1 for all cores).")
    return n_permutations


def _validate_non_degenerate(y_arr, x_arr):
    """Reject constant target/source series, for which predictive tests are undefined."""
    if np.any(np.ptp(y_arr, axis=0) == 0):
        raise ValueError("Target y is constant; nonlinear Granger predictability is undefined.")
    if np.any(np.ptp(x_arr, axis=0) == 0):
        raise ValueError("At least one source x column is constant; remove constant source columns before testing.")


def _make_permutation_rngs(seed, n_permutations):
    """Create independent deterministic RNG streams, independent of execution mode."""
    children = np.random.SeedSequence(int(seed)).spawn(int(n_permutations))
    return [np.random.default_rng(child) for child in children]


def _scale_features(X_tr, X_te):
    if X_tr.ndim == 2:
        sc = StandardScaler()
        return sc.fit_transform(X_tr), sc.transform(X_te)
    elif X_tr.ndim == 3:
        n_tr, seq_len, n_feat = X_tr.shape
        n_te = X_te.shape[0]
        sc = StandardScaler()
        return (
            sc.fit_transform(X_tr.reshape(-1, n_feat)).reshape(n_tr, seq_len, n_feat),
            sc.transform(X_te.reshape(-1, n_feat)).reshape(n_te, seq_len, n_feat),
        )
    raise ValueError(f"Unsupported feature rank: {X_tr.ndim}")


def _fit_and_predict(
    model_key, X_tr, X_te, y_tr, seed, scale=True, scale_y=False,
    init_weights=None, return_model=False, **model_kwargs,
):
    X_tr_u, X_te_u = _scale_features(X_tr, X_te) if scale else (X_tr, X_te)
    if scale_y:
        y_sc = StandardScaler()
        y_tr_u = y_sc.fit_transform(y_tr.reshape(-1, 1)).ravel()
    else:
        y_sc, y_tr_u = None, y_tr
    input_shape = (X_tr_u.shape[1], X_tr_u.shape[2]) if X_tr_u.ndim == 3 else X_tr_u.shape[1]
    model = create_model(model_key, input_shape, random_state=seed, **model_kwargs)
    if init_weights is not None and model_key in DL_MODELS:
        model.set_weights(init_weights)
    fit_model(model, X_tr_u, y_tr_u, model_key, **model_kwargs)
    pred = predict_model(model, X_te_u, model_key)
    if y_sc is not None:
        pred = y_sc.inverse_transform(pred.reshape(-1, 1)).ravel()
    return (pred, model) if return_model else pred


def _compute_mse(y_te, pred, te_slices=None, weighting="pooled"):
    if weighting == "pooled" or te_slices is None:
        return float(mean_squared_error(y_te, pred)), None
    elif weighting == "entity_equal":
        mses = [float(mean_squared_error(y_te[a:b], pred[a:b])) for a, b in te_slices]
        return float(np.mean(mses)), mses
    raise ValueError("weighting must be 'pooled' or 'entity_equal'")


def _compute_effect_sizes(mse_r, mse_f, p_stats):
    obs_stat = float((mse_r - mse_f) / (mse_r + 1e-12))
    partial_r2 = float(np.clip(obs_stat, 0.0, 1.0 - 1e-12))
    cohens_f2 = float(partial_r2 / (1.0 - partial_r2 + 1e-12))
    ratio = max(mse_r, 1e-12) / max(mse_f, 1e-12)
    te_nats = float(max(0.0, 0.5 * np.log(ratio)))
    te_bits = float(te_nats / np.log(2.0))
    null_mean, null_std = float(np.mean(p_stats)), float(np.std(p_stats))
    z_score = float((obs_stat - null_mean) / (null_std + 1e-12))
    return {
        "observed_statistic": obs_stat,
        "partial_r2": partial_r2,
        "cohens_f2": cohens_f2,
        "transfer_entropy_nats": te_nats,
        "transfer_entropy_bits": te_bits,
        "z_score": z_score,
        "null_mean": null_mean,
        "null_std": null_std,
    }


def _resolve_conditional_null(z_present, conditional_null):
    if not z_present:
        return "unconditional"
    if conditional_null is None:
        return "residual"
    if not isinstance(conditional_null, str):
        raise ValueError("conditional_null must be 'residual', 'knn', or 'unconditional'.")
    mode = conditional_null.lower()
    if mode not in ("residual", "knn", "unconditional"):
        raise ValueError("conditional_null must be 'residual', 'knn', or 'unconditional'")
    return mode


def _select_lag_ts(y_arr, z_arr, model_key, is_seq, is_dl, max_lag, test_size, seed, scale, scale_y, model_kwargs):
    best_lag, best_mse = 1, np.inf
    max_valid = min(int(max_lag), max(1, int(len(y_arr) * (1.0 - test_size)) - 6))
    for cand in range(1, max_valid + 1):
        dummy_x = np.zeros_like(y_arr)
        _, X_r, y_t = prepare_sequential_data(y_arr, dummy_x, lag=cand, z=z_arr) if is_seq else prepare_data(y_arr, dummy_x, lag=cand, z=z_arr)
        split = int(len(y_t) * (1.0 - test_size))
        in_sp = max(3, int(split * 0.8))
        if split - in_sp < 2:
            continue
        pred = _fit_and_predict(model_key, X_r[:in_sp], X_r[in_sp:split], y_t[:in_sp], seed=seed, scale=scale, scale_y=scale_y, **model_kwargs)
        mse = float(mean_squared_error(y_t[in_sp:split], pred))
        clean_backend(clear_tf=is_dl)
        if mse < best_mse:
            best_mse, best_lag = mse, cand
    if not np.isfinite(best_mse):
        raise ValueError("Automatic time-series lag selection found no valid candidate. Increase the training sample or reduce max_lag.")
    return best_lag


def _select_lag_panel(y, x, entity_id, time, z, model_key, is_seq, is_dl, max_lag, test_size, entity_effects, seed, scale, scale_y, model_kwargs):
    best_lag, best_mse = 1, np.inf
    for cand in range(1, int(max_lag) + 1):
        try:
            ents = split_panel_entities(y=y, x=x, entity_id=entity_id, time=time, lag=cand, z=z, test_size=test_size, entity_effects=entity_effects)
        except ValueError:
            break
        _, _, X_r_tr, _, y_tr, _ = build_panel_matrices(ents, lag=cand, sequential=is_seq, entity_effects=entity_effects, permute_x=False)
        in_sp = max(4, int(len(y_tr) * 0.8))
        if len(y_tr) - in_sp < 2:
            continue
        pred = _fit_and_predict(model_key, X_r_tr[:in_sp], X_r_tr[in_sp:], y_tr[:in_sp], seed=seed, scale=scale, scale_y=scale_y, **model_kwargs)
        mse = float(mean_squared_error(y_tr[in_sp:], pred))
        clean_backend(clear_tf=is_dl)
        if mse < best_mse:
            best_mse, best_lag = mse, cand
    if not np.isfinite(best_mse):
        raise ValueError("Automatic panel lag selection found no valid candidate. Increase observations per entity or reduce max_lag.")
    return best_lag


class CausalityTest:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def run_test(
        self, y, x, z=None, lag=2, max_lag=5, model_type="mlp", test_size=0.2,
        n_permutations=99, block_size=None, bootstrap_type="circular",
        conditional_null="residual", knn_k=7, scale=True, alpha=0.05,
        n_jobs_perm=1, warm_start=False, warm_start_epochs=None, **kwargs,
    ):
        n_permutations = _validate_test_configuration(alpha, n_permutations, test_size, n_jobs_perm)
        model_key = str(model_type).lower()
        is_dl, is_seq = model_key in DL_MODELS, model_key in SEQ_MODELS
        scale_y = scale and (is_dl or model_key == "kernel_ridge")
        cond_mode = _resolve_conditional_null(z is not None, conditional_null)
        model_kwargs = dict(kwargs)
        base_seed = model_kwargs.pop("random_state", self.random_state)
        if base_seed is None:
            base_seed = int(np.random.SeedSequence().generate_state(1)[0])
        if isinstance(base_seed, bool) or not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
            raise ValueError("random_state must be a non-negative integer or None.")
        base_seed = int(base_seed)
        validate_model_kwargs(model_key, model_kwargs)
        if warm_start and not is_dl:
            raise ValueError("warm_start is available only for TensorFlow neural models.")
        if warm_start_epochs is not None and (
            isinstance(warm_start_epochs, bool)
            or not isinstance(warm_start_epochs, (int, np.integer))
            or warm_start_epochs < 1
        ):
            raise ValueError("warm_start_epochs must be a positive integer or None.")
        clean_backend(clear_tf=is_dl)

        y_arr, x_arr = to_2d_array(y, "y"), to_2d_array(x, "x")
        z_arr = to_2d_array(z, "z") if z is not None else None
        if len(y_arr) != len(x_arr) or (z_arr is not None and len(z_arr) != len(y_arr)):
            raise ValueError("y, x, and z must have the same number of observations.")
        _validate_non_degenerate(y_arr, x_arr)
        if isinstance(lag, str) and lag.lower() == "auto":
            if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 1:
                raise ValueError("max_lag must be a positive integer.")
            lag = _select_lag_ts(y_arr, z_arr, model_key, is_seq, is_dl, max_lag, test_size, base_seed, scale, scale_y, model_kwargs)
        elif isinstance(lag, str):
            raise ValueError("lag must be a positive integer or 'auto'.")
        X_f, X_r, y_t = prepare_sequential_data(y_arr, x_arr, lag=lag, z=z_arr) if is_seq else prepare_data(y_arr, x_arr, lag=lag, z=z_arr)

        n_samples = len(y_t)
        split = int(n_samples * (1.0 - test_size))
        if split < 5 or (n_samples - split) < 5:
            raise ValueError(f"Dataset too small ({n_samples}) for test split {test_size}")
        X_f_tr, X_f_te = X_f[:split], X_f[split:]
        X_r_tr, X_r_te = X_r[:split], X_r[split:]
        y_tr, y_te = y_t[:split], y_t[split:]

        pred_r = _fit_and_predict(model_key, X_r_tr, X_r_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, **model_kwargs)
        mse_r = float(mean_squared_error(y_te, pred_r))
        clean_backend(clear_tf=is_dl)

        pred_f, model_f = _fit_and_predict(
            model_key, X_f_tr, X_f_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, return_model=True, **model_kwargs
        )
        mse_f = float(mean_squared_error(y_te, pred_f))
        warm_weights = model_f.get_weights() if (warm_start and is_dl) else None
        del model_f
        clean_backend(clear_tf=is_dl)

        resid_info, knn_tr, knn_te = None, None, None
        if cond_mode == "residual":
            resid_info = fit_conditional_residualizer(y_arr, x_arr, z_arr, lag=lag, raw_split=lag + split, seed=base_seed)
        elif cond_mode == "knn":
            knn_tr, knn_te = build_knn_plan(X_r_tr, k=knn_k, theiler=lag), build_knn_plan(X_r_te, k=knn_k, theiler=lag)

        d_x = x_arr.shape[1]
        perm_kw = dict(model_kwargs)
        if warm_weights is not None:
            perm_kw["_override_epochs"] = warm_start_epochs or max(4, model_kwargs.get("epochs", 30) // 3)

        def _one_perm(i, rng_i, inner_single=False):
            if cond_mode == "knn":
                X_fp_tr = apply_knn_x_swap(X_f_tr, sample_knn_permutation(knn_tr, rng_i), lag=lag, d_x=d_x, sequential=is_seq)
                X_fp_te = apply_knn_x_swap(X_f_te, sample_knn_permutation(knn_te, rng_i), lag=lag, d_x=d_x, sequential=is_seq)
            else:
                x_p = sample_residual_conditional_x(resid_info, block_size=block_size, rng=rng_i, lag=lag, bootstrap_type=bootstrap_type) if cond_mode == "residual" else block_permutation(x_arr, block_size=block_size, rng=rng_i, lag=lag, bootstrap_type=bootstrap_type)
                X_fp, _, _ = prepare_sequential_data(y_arr, x_p, lag=lag, z=z_arr) if is_seq else prepare_data(y_arr, x_p, lag=lag, z=z_arr)
                X_fp_tr, X_fp_te = X_fp[:split], X_fp[split:]
            # Fix estimator-level threading across serial/parallel inference paths.
            kw_i = {**perm_kw, "_inner_single_thread": True}
            pred_p = _fit_and_predict(model_key, X_fp_tr, X_fp_te, y_tr, seed=base_seed + i + 1, scale=scale, scale_y=scale_y, init_weights=warm_weights, **kw_i)
            return (mse_r - float(mean_squared_error(y_te, pred_p))) / (mse_r + 1e-12)

        permutation_rngs = _make_permutation_rngs(base_seed, n_permutations)
        if (not is_dl) and n_jobs_perm != 1:
            p_stats = Parallel(n_jobs=n_jobs_perm)(
                delayed(_one_perm)(i, permutation_rngs[i], True) for i in range(n_permutations)
            )
        else:
            p_stats = []
            for i in range(n_permutations):
                p_stats.append(_one_perm(i, permutation_rngs[i], False))
                if is_dl:
                    clean_backend(clear_tf=True)

        p_stats = np.asarray(p_stats, dtype=np.float64)
        eff = _compute_effect_sizes(mse_r, mse_f, p_stats)
        p_val = (np.sum(p_stats >= eff["observed_statistic"]) + 1.0) / (n_permutations + 1.0)
        return {
            "p_value": float(p_val),
            "is_causal": bool(p_val < alpha),
            **eff,
            "mse_full": mse_f,
            "mse_restricted": mse_r,
            "null_distribution": p_stats.tolist(),
            "model_type": model_key,
            "lag": int(lag),
            "bootstrap_type": bootstrap_type,
            "conditional_null": cond_mode,
            "n_permutations": int(n_permutations),
            "n_train": int(split),
            "n_test": int(n_samples - split),
            "scaled": bool(scale),
        }

    def bidirectional_test(self, y, x, z=None, **kwargs):
        res_xy = self.run_test(y=y, x=x, z=z, **kwargs)
        res_yx = self.run_test(y=x, x=y, z=z, **kwargs)
        c_xy, c_yx = res_xy["is_causal"], res_yx["is_causal"]
        rel = "bidirectional" if (c_xy and c_yx) else ("x_causes_y" if c_xy else ("y_causes_x" if c_yx else "no_causality"))
        return {"x_to_y": res_xy, "y_to_x": res_yx, "relationship": rel}

    def causality_network(self, data, variables=None, conditional=True, alpha=0.05, fdr=True, max_pairs=None, **kwargs):
        """Test ordered variable pairs and guard the O(V^2) search size."""
        df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data
        cols = list(variables) if variables is not None else list(df.columns)
        if len(cols) < 2 or len(set(cols)) != len(cols):
            raise ValueError("variables must contain at least two unique column names.")
        n_pairs = len(cols) * (len(cols) - 1)
        if max_pairs is not None:
            if isinstance(max_pairs, bool) or int(max_pairs) != max_pairs or int(max_pairs) < 1:
                raise ValueError("max_pairs must be a positive integer or None.")
            if n_pairs > int(max_pairs):
                raise ValueError(f"Network request contains {n_pairs} ordered pairs, exceeding max_pairs={max_pairs}.")
        records = []
        for src in cols:
            for tgt in cols:
                if src == tgt:
                    continue
                others = [c for c in cols if c not in (src, tgt)]
                z_mat = df[others].to_numpy() if (conditional and len(others) > 0) else None
                res = self.run_test(y=df[tgt].to_numpy(), x=df[src].to_numpy(), z=z_mat, alpha=alpha, **kwargs)
                records.append({
                    "source": src, "target": tgt, "p_value": res["p_value"],
                    "observed_statistic": res["observed_statistic"], "partial_r2": res["partial_r2"],
                    "cohens_f2": res["cohens_f2"], "transfer_entropy_nats": res["transfer_entropy_nats"],
                    "transfer_entropy_bits": res["transfer_entropy_bits"], "z_score": res["z_score"],
                    "conditional_null": res["conditional_null"], "lag": res["lag"],
                })
        out = pd.DataFrame(records)
        if len(out) > 0:
            out["p_value_fdr"] = benjamini_hochberg(out["p_value"].to_numpy()) if fdr else out["p_value"]
            out["is_causal"] = out["p_value"] < alpha
            out["is_causal_fdr"] = out["p_value_fdr"] < alpha
        return out


class ConditionalCausalityTest(CausalityTest):
    def run_test(self, y, x, z, lag=2, model_type="mlp", conditional_null="residual", **kwargs):
        if z is None:
            raise ValueError("Conditioning variable Z is required")
        return super().run_test(y=y, x=x, z=z, lag=lag, model_type=model_type, conditional_null=conditional_null, **kwargs)


class PanelCausalityTest:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def run_test(
        self, y, x, entity_id, time=None, z=None, lag=2, max_lag=5, model_type="mlp", test_size=0.2,
        n_permutations=99, block_size=None, bootstrap_type="circular", conditional_null="residual",
        knn_k=7, entity_effects="demean", weighting="pooled", scale=True, alpha=0.05,
        n_jobs_perm=1, warm_start=False, warm_start_epochs=None, **kwargs,
    ):
        n_permutations = _validate_test_configuration(alpha, n_permutations, test_size, n_jobs_perm)
        model_key = str(model_type).lower()
        is_dl, is_seq = model_key in DL_MODELS, model_key in SEQ_MODELS
        scale_y = scale and (is_dl or model_key == "kernel_ridge")
        cond_mode = _resolve_conditional_null(z is not None, conditional_null)
        model_kwargs = dict(kwargs)
        base_seed = model_kwargs.pop("random_state", self.random_state)
        if base_seed is None:
            base_seed = int(np.random.SeedSequence().generate_state(1)[0])
        if isinstance(base_seed, bool) or not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
            raise ValueError("random_state must be a non-negative integer or None.")
        base_seed = int(base_seed)
        validate_model_kwargs(model_key, model_kwargs)
        if warm_start and not is_dl:
            raise ValueError("warm_start is available only for TensorFlow neural models.")
        if warm_start_epochs is not None and (
            isinstance(warm_start_epochs, bool)
            or not isinstance(warm_start_epochs, (int, np.integer))
            or warm_start_epochs < 1
        ):
            raise ValueError("warm_start_epochs must be a positive integer or None.")
        y_check, x_check = to_2d_array(y, "y"), to_2d_array(x, "x")
        if len(y_check) != len(x_check) or (z is not None and len(to_2d_array(z, "z")) != len(y_check)):
            raise ValueError("y, x, and z must have the same number of observations.")
        _validate_non_degenerate(y_check, x_check)
        clean_backend(clear_tf=is_dl)
        if isinstance(lag, str) and lag.lower() == "auto":
            if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 1:
                raise ValueError("max_lag must be a positive integer.")
            lag = _select_lag_panel(y, x, entity_id, time, z, model_key, is_seq, is_dl, max_lag, test_size, entity_effects, base_seed, scale, scale_y, model_kwargs)
        elif isinstance(lag, str):
            raise ValueError("lag must be a positive integer or 'auto'.")
        if weighting not in ("pooled", "entity_equal"):
            raise ValueError("weighting must be 'pooled' or 'entity_equal'.")
        entities = split_panel_entities(y=y, x=x, entity_id=entity_id, time=time, lag=lag, z=z, test_size=test_size, entity_effects=entity_effects)
        if cond_mode == "residual":
            attach_panel_conditional_residuals(entities, lag=lag, entity_effects=entity_effects, seed=base_seed)
        X_f_tr, X_f_te, X_r_tr, X_r_te, y_tr, y_te, tr_slices, te_slices = build_panel_matrices(
            entities, lag=lag, sequential=is_seq, entity_effects=entity_effects, permute_x=False, return_slices=True
        )

        pred_r = _fit_and_predict(model_key, X_r_tr, X_r_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, **model_kwargs)
        mse_r, mses_r_ent = _compute_mse(y_te, pred_r, te_slices=te_slices, weighting=weighting)
        if mses_r_ent is None:
            mses_r_ent = [float(mean_squared_error(y_te[a:b], pred_r[a:b])) for a, b in te_slices]
        clean_backend(clear_tf=is_dl)

        pred_f, model_f = _fit_and_predict(
            model_key, X_f_tr, X_f_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, return_model=True, **model_kwargs
        )
        mse_f, mses_f_ent = _compute_mse(y_te, pred_f, te_slices=te_slices, weighting=weighting)
        if mses_f_ent is None:
            mses_f_ent = [float(mean_squared_error(y_te[a:b], pred_f[a:b])) for a, b in te_slices]
        warm_weights = model_f.get_weights() if (warm_start and is_dl) else None
        del model_f
        clean_backend(clear_tf=is_dl)
        entity_improved_ratio = float(np.mean([mf < mr for mf, mr in zip(mses_f_ent, mses_r_ent)]))

        knn_tr_plans, knn_te_plans, knn_tr_pooled, knn_te_pooled = None, None, None, None
        if cond_mode == "knn":
            if min(b - a for a, b in tr_slices) >= knn_k + 2 and min(b - a for a, b in te_slices) >= knn_k + 2:
                knn_tr_plans = [build_knn_plan(X_r_tr[a:b], k=knn_k, theiler=lag) for a, b in tr_slices]
                knn_te_plans = [build_knn_plan(X_r_te[a:b], k=knn_k, theiler=lag) for a, b in te_slices]
            else:
                knn_tr_pooled = build_knn_plan(X_r_tr, k=knn_k, theiler=0)
                knn_te_pooled = build_knn_plan(X_r_te, k=knn_k, theiler=0)

        d_x = entities[0]["x"].shape[1]
        perm_kw = dict(model_kwargs)
        if warm_weights is not None:
            perm_kw["_override_epochs"] = warm_start_epochs or max(4, model_kwargs.get("epochs", 30) // 3)

        def _one_perm(i, rng_i, inner_single=False):
            if cond_mode == "knn":
                if knn_tr_plans is not None:
                    perm_tr = np.concatenate([a + sample_knn_permutation(pl, rng_i) for pl, (a, _) in zip(knn_tr_plans, tr_slices)])
                    perm_te = np.concatenate([a + sample_knn_permutation(pl, rng_i) for pl, (a, _) in zip(knn_te_plans, te_slices)])
                else:
                    perm_tr, perm_te = sample_knn_permutation(knn_tr_pooled, rng_i), sample_knn_permutation(knn_te_pooled, rng_i)
                X_fp_tr = apply_knn_x_swap(X_f_tr, perm_tr, lag=lag, d_x=d_x, sequential=is_seq)
                X_fp_te = apply_knn_x_swap(X_f_te, perm_te, lag=lag, d_x=d_x, sequential=is_seq)
            else:
                X_fp_tr, X_fp_te, _, _, _, _ = build_panel_matrices(
                    entities, lag=lag, sequential=is_seq, entity_effects=entity_effects,
                    permute_x=True, block_size=block_size, rng=rng_i, bootstrap_type=bootstrap_type, conditional_null=cond_mode
                )
            # Fix estimator-level threading across serial/parallel inference paths.
            kw_i = {**perm_kw, "_inner_single_thread": True}
            pred_p = _fit_and_predict(model_key, X_fp_tr, X_fp_te, y_tr, seed=base_seed + i + 1, scale=scale, scale_y=scale_y, init_weights=warm_weights, **kw_i)
            mse_p, _ = _compute_mse(y_te, pred_p, te_slices=te_slices, weighting=weighting)
            return (mse_r - mse_p) / (mse_r + 1e-12)

        permutation_rngs = _make_permutation_rngs(base_seed, n_permutations)
        if (not is_dl) and n_jobs_perm != 1:
            p_stats = Parallel(n_jobs=n_jobs_perm)(
                delayed(_one_perm)(i, permutation_rngs[i], True) for i in range(n_permutations)
            )
        else:
            p_stats = []
            for i in range(n_permutations):
                p_stats.append(_one_perm(i, permutation_rngs[i], False))
                if is_dl:
                    clean_backend(clear_tf=True)

        p_stats = np.asarray(p_stats, dtype=np.float64)
        eff = _compute_effect_sizes(mse_r, mse_f, p_stats)
        p_val = (np.sum(p_stats >= eff["observed_statistic"]) + 1.0) / (n_permutations + 1.0)
        return {
            "p_value": float(p_val),
            "is_causal": bool(p_val < alpha),
            **eff,
            "mse_full": mse_f,
            "mse_restricted": mse_r,
            "entity_improved_ratio": entity_improved_ratio,
            "null_distribution": p_stats.tolist(),
            "model_type": model_key,
            "lag": int(lag),
            "bootstrap_type": bootstrap_type,
            "conditional_null": cond_mode,
            "weighting": weighting,
            "entity_effects": entity_effects,
            "n_entities": len(entities),
            "n_permutations": int(n_permutations),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "scaled": bool(scale),
        }

    def bidirectional_test(self, y, x, entity_id, time=None, z=None, **kwargs):
        res_xy = self.run_test(y=y, x=x, entity_id=entity_id, time=time, z=z, **kwargs)
        res_yx = self.run_test(y=x, x=y, entity_id=entity_id, time=time, z=z, **kwargs)
        c_xy, c_yx = res_xy["is_causal"], res_yx["is_causal"]
        rel = "bidirectional" if (c_xy and c_yx) else ("x_causes_y" if c_xy else ("y_causes_x" if c_yx else "no_causality"))
        return {"x_to_y": res_xy, "y_to_x": res_yx, "relationship": rel}

    def causality_network(self, df, entity_col, time_col=None, variables=None, conditional=True, alpha=0.05, fdr=True, max_pairs=None, **kwargs):
        """Test ordered panel variable pairs and guard the O(V^2) search size."""
        cols = list(variables) if variables is not None else [c for c in df.columns if c not in (entity_col, time_col)]
        if len(cols) < 2 or len(set(cols)) != len(cols):
            raise ValueError("variables must contain at least two unique column names.")
        n_pairs = len(cols) * (len(cols) - 1)
        if max_pairs is not None:
            if isinstance(max_pairs, bool) or int(max_pairs) != max_pairs or int(max_pairs) < 1:
                raise ValueError("max_pairs must be a positive integer or None.")
            if n_pairs > int(max_pairs):
                raise ValueError(f"Panel network request contains {n_pairs} ordered pairs, exceeding max_pairs={max_pairs}.")
        ent, t_arr = df[entity_col].to_numpy(), (df[time_col].to_numpy() if time_col is not None else None)
        records = []
        for src in cols:
            for tgt in cols:
                if src == tgt:
                    continue
                others = [c for c in cols if c not in (src, tgt)]
                z_mat = df[others].to_numpy() if (conditional and len(others) > 0) else None
                res = self.run_test(y=df[tgt].to_numpy(), x=df[src].to_numpy(), entity_id=ent, time=t_arr, z=z_mat, alpha=alpha, **kwargs)
                records.append({
                    "source": src, "target": tgt, "p_value": res["p_value"],
                    "observed_statistic": res["observed_statistic"], "partial_r2": res["partial_r2"],
                    "cohens_f2": res["cohens_f2"], "transfer_entropy_nats": res["transfer_entropy_nats"],
                    "transfer_entropy_bits": res["transfer_entropy_bits"], "z_score": res["z_score"],
                    "entity_improved_ratio": res["entity_improved_ratio"],
                    "conditional_null": res["conditional_null"], "lag": res["lag"],
                })
        out = pd.DataFrame(records)
        if len(out) > 0:
            out["p_value_fdr"] = benjamini_hochberg(out["p_value"].to_numpy()) if fdr else out["p_value"]
            out["is_causal"] = out["p_value"] < alpha
            out["is_causal_fdr"] = out["p_value_fdr"] < alpha
        return out


class ConditionalPanelCausalityTest(PanelCausalityTest):
    def run_test(self, y, x, entity_id, z, time=None, lag=2, model_type="mlp", conditional_null="residual", **kwargs):
        if z is None:
            raise ValueError("Conditioning variable Z is required")
        return super().run_test(y=y, x=x, entity_id=entity_id, time=time, z=z, lag=lag, model_type=model_type, conditional_null=conditional_null, **kwargs)

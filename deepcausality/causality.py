import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from .utils import (
    prepare_data,
    prepare_sequential_data,
    block_permutation,
    to_2d_array,
    split_panel_entities,
    build_panel_matrices,
    benjamini_hochberg,
)
from .models import (
    DL_MODELS,
    SEQ_MODELS,
    create_model,
    fit_model,
    predict_model,
    clean_backend,
)


def _scale_features(X_tr, X_te):
    if X_tr.ndim == 2:
        scaler = StandardScaler()
        return scaler.fit_transform(X_tr), scaler.transform(X_te)
    elif X_tr.ndim == 3:
        n_tr, seq_len, n_feat = X_tr.shape
        n_te = X_te.shape[0]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr.reshape(-1, n_feat)).reshape(n_tr, seq_len, n_feat)
        X_te_s = scaler.transform(X_te.reshape(-1, n_feat)).reshape(n_te, seq_len, n_feat)
        return X_tr_s, X_te_s
    raise ValueError(f"Unsupported feature rank: {X_tr.ndim}")


def _fit_and_predict(
    model_key,
    X_tr,
    X_te,
    y_tr,
    seed,
    scale=True,
    scale_y=False,
    **model_kwargs,
):
    if scale:
        X_tr_u, X_te_u = _scale_features(X_tr, X_te)
    else:
        X_tr_u, X_te_u = X_tr, X_te

    if scale_y:
        y_scaler = StandardScaler()
        y_tr_u = y_scaler.fit_transform(y_tr.reshape(-1, 1)).ravel()
    else:
        y_scaler = None
        y_tr_u = y_tr

    input_shape = (X_tr_u.shape[1], X_tr_u.shape[2]) if X_tr_u.ndim == 3 else X_tr_u.shape[1]
    model = create_model(model_key, input_shape, random_state=seed, **model_kwargs)
    fit_model(model, X_tr_u, y_tr_u, model_key, **model_kwargs)
    pred = predict_model(model, X_te_u, model_key)

    if y_scaler is not None:
        pred = y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()
    return pred


def _compute_mse(y_te, pred, te_slices=None, weighting="pooled"):
    if weighting == "pooled" or te_slices is None:
        return float(mean_squared_error(y_te, pred)), None
    elif weighting == "entity_equal":
        mses = [float(mean_squared_error(y_te[a:b], pred[a:b])) for a, b in te_slices]
        return float(np.mean(mses)), mses
    raise ValueError("weighting must be 'pooled' or 'entity_equal'")


def _select_lag_ts(y_arr, z_arr, model_key, is_seq, is_dl, max_lag, test_size, seed, scale, scale_y, model_kwargs):
    best_lag, best_mse = 1, np.inf
    n = len(y_arr)
    max_valid = min(int(max_lag), max(1, int(n * (1.0 - test_size)) - 6))
    for cand in range(1, max_valid + 1):
        dummy_x = np.zeros_like(y_arr)
        if is_seq:
            _, X_r, y_t = prepare_sequential_data(y_arr, dummy_x, lag=cand, z=z_arr)
        else:
            _, X_r, y_t = prepare_data(y_arr, dummy_x, lag=cand, z=z_arr)
        split = int(len(y_t) * (1.0 - test_size))
        in_sp = max(3, int(split * 0.8))
        if split - in_sp < 2:
            continue
        pred = _fit_and_predict(
            model_key, X_r[:in_sp], X_r[in_sp:split], y_t[:in_sp],
            seed=seed, scale=scale, scale_y=scale_y, **model_kwargs
        )
        mse = float(mean_squared_error(y_t[in_sp:split], pred))
        clean_backend(clear_tf=is_dl)
        if mse < best_mse:
            best_mse, best_lag = mse, cand
    return best_lag


def _select_lag_panel(
    y, x, entity_id, time, z, model_key, is_seq, is_dl, max_lag, test_size, entity_effects, seed, scale, scale_y, model_kwargs
):
    best_lag, best_mse = 1, np.inf
    for cand in range(1, int(max_lag) + 1):
        try:
            ents = split_panel_entities(
                y=y, x=x, entity_id=entity_id, time=time,
                lag=cand, z=z, test_size=test_size, entity_effects=entity_effects,
            )
        except ValueError:
            break
        _, _, X_r_tr, _, y_tr, _ = build_panel_matrices(
            ents, lag=cand, sequential=is_seq, entity_effects=entity_effects, permute_x=False
        )
        in_sp = max(4, int(len(y_tr) * 0.8))
        if len(y_tr) - in_sp < 2:
            continue
        pred = _fit_and_predict(
            model_key, X_r_tr[:in_sp], X_r_tr[in_sp:], y_tr[:in_sp],
            seed=seed, scale=scale, scale_y=scale_y, **model_kwargs
        )
        mse = float(mean_squared_error(y_tr[in_sp:], pred))
        clean_backend(clear_tf=is_dl)
        if mse < best_mse:
            best_mse, best_lag = mse, cand
    return best_lag


class CausalityTest:
    """Multivariate Nonlinear Granger Causality Engine."""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def run_test(
        self,
        y,
        x,
        z=None,
        lag=2,
        max_lag=5,
        model_type="mlp",
        test_size=0.2,
        n_permutations=99,
        block_size=None,
        bootstrap_type="circular",
        scale=True,
        alpha=0.05,
        **kwargs,
    ):
        model_key = model_type.lower()
        is_dl = model_key in DL_MODELS
        is_seq = model_key in SEQ_MODELS
        scale_y = scale and (is_dl or model_key == "kernel_ridge")

        model_kwargs = dict(kwargs)
        base_seed = model_kwargs.pop("random_state", self.random_state)

        if (1.0 / (n_permutations + 1.0)) >= alpha:
            warnings.warn(
                f"n_permutations={n_permutations} cannot yield p_value < alpha={alpha} "
                f"(minimum achievable p_value={1.0 / (n_permutations + 1.0):.4f}).",
                UserWarning,
            )
        clean_backend(clear_tf=is_dl)
        y_arr = to_2d_array(y, "y")
        x_arr = to_2d_array(x, "x")
        z_arr = to_2d_array(z, "z") if z is not None else None

        if isinstance(lag, str) and lag.lower() == "auto":
            lag = _select_lag_ts(
                y_arr, z_arr, model_key, is_seq, is_dl, max_lag, test_size, base_seed, scale, scale_y, model_kwargs
            )

        if is_seq:
            X_f, X_r, y_t = prepare_sequential_data(y_arr, x_arr, lag=lag, z=z_arr)
        else:
            X_f, X_r, y_t = prepare_data(y_arr, x_arr, lag=lag, z=z_arr)

        n_samples = len(y_t)
        split = int(n_samples * (1.0 - test_size))
        if split < 5 or (n_samples - split) < 5:
            raise ValueError(f"Dataset too small ({n_samples}) for test split {test_size}")

        X_f_tr, X_f_te = X_f[:split], X_f[split:]
        X_r_tr, X_r_te = X_r[:split], X_r[split:]
        y_tr, y_te = y_t[:split], y_t[split:]

        pred_r = _fit_and_predict(
            model_key, X_r_tr, X_r_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, **model_kwargs
        )
        mse_r = float(mean_squared_error(y_te, pred_r))
        clean_backend(clear_tf=is_dl)

        pred_f = _fit_and_predict(
            model_key, X_f_tr, X_f_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, **model_kwargs
        )
        mse_f = float(mean_squared_error(y_te, pred_f))
        clean_backend(clear_tf=is_dl)

        obs_stat = (mse_r - mse_f) / (mse_r + 1e-12)

        p_stats = []
        for i in range(n_permutations):
            x_p = block_permutation(
                x_arr, block_size=block_size, rng=self.rng, lag=lag, bootstrap_type=bootstrap_type
            )
            if is_seq:
                X_fp, _, _ = prepare_sequential_data(y_arr, x_p, lag=lag, z=z_arr)
            else:
                X_fp, _, _ = prepare_data(y_arr, x_p, lag=lag, z=z_arr)

            pred_p = _fit_and_predict(
                model_key, X_fp[:split], X_fp[split:], y_tr,
                seed=base_seed + i + 1, scale=scale, scale_y=scale_y, **model_kwargs
            )
            mse_p = float(mean_squared_error(y_te, pred_p))
            p_stats.append((mse_r - mse_p) / (mse_r + 1e-12))
            clean_backend(clear_tf=is_dl)

        p_stats = np.asarray(p_stats, dtype=np.float64)
        p_val = (np.sum(p_stats >= obs_stat) + 1.0) / (n_permutations + 1.0)
        null_mean = float(np.mean(p_stats))
        null_std = float(np.std(p_stats))
        z_score = float((obs_stat - null_mean) / (null_std + 1e-12))

        return {
            "p_value": float(p_val),
            "is_causal": bool(p_val < alpha),
            "observed_statistic": float(obs_stat),
            "z_score": z_score,
            "null_mean": null_mean,
            "null_std": null_std,
            "mse_full": mse_f,
            "mse_restricted": mse_r,
            "model_type": model_key,
            "lag": int(lag),
            "bootstrap_type": bootstrap_type,
            "n_permutations": int(n_permutations),
            "n_train": int(split),
            "n_test": int(n_samples - split),
            "scaled": bool(scale),
        }

    def bidirectional_test(self, y, x, z=None, **kwargs):
        """Test both X -> Y and Y -> X."""
        res_xy = self.run_test(y=y, x=x, z=z, **kwargs)
        res_yx = self.run_test(y=x, x=y, z=z, **kwargs)
        c_xy, c_yx = res_xy["is_causal"], res_yx["is_causal"]
        if c_xy and c_yx:
            summary = "bidirectional"
        elif c_xy:
            summary = "x_causes_y"
        elif c_yx:
            summary = "y_causes_x"
        else:
            summary = "no_causality"
        return {"x_to_y": res_xy, "y_to_x": res_yx, "relationship": summary}

    def causality_network(self, data, variables=None, conditional=True, alpha=0.05, fdr=True, **kwargs):
        """Discover directed causal graph across all variable pairs with optional BH-FDR correction."""
        df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data
        cols = list(variables) if variables is not None else list(df.columns)
        records = []
        for src in cols:
            for tgt in cols:
                if src == tgt:
                    continue
                others = [c for c in cols if c not in (src, tgt)]
                z_mat = df[others].to_numpy() if (conditional and len(others) > 0) else None
                res = self.run_test(y=df[tgt].to_numpy(), x=df[src].to_numpy(), z=z_mat, alpha=alpha, **kwargs)
                records.append({
                    "source": src,
                    "target": tgt,
                    "p_value": res["p_value"],
                    "observed_statistic": res["observed_statistic"],
                    "z_score": res["z_score"],
                    "lag": res["lag"],
                })
        out = pd.DataFrame(records)
        if len(out) > 0:
            out["p_value_fdr"] = benjamini_hochberg(out["p_value"].to_numpy()) if fdr else out["p_value"]
            out["is_causal"] = out["p_value"] < alpha
            out["is_causal_fdr"] = out["p_value_fdr"] < alpha
        return out


class ConditionalCausalityTest(CausalityTest):
    """Conditional Multivariate Nonlinear Granger Causality (X -> Y | Z)."""

    def run_test(self, y, x, z, lag=2, model_type="mlp", **kwargs):
        if z is None:
            raise ValueError("Conditioning variable Z is required")
        return super().run_test(y=y, x=x, z=z, lag=lag, model_type=model_type, **kwargs)


class PanelCausalityTest:
    """Pooled Nonlinear Granger Causality Engine for Balanced & Unbalanced Panel Data."""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def run_test(
        self,
        y,
        x,
        entity_id,
        time=None,
        z=None,
        lag=2,
        max_lag=5,
        model_type="mlp",
        test_size=0.2,
        n_permutations=99,
        block_size=None,
        bootstrap_type="circular",
        entity_effects="demean",
        weighting="pooled",
        scale=True,
        alpha=0.05,
        **kwargs,
    ):
        model_key = model_type.lower()
        is_dl = model_key in DL_MODELS
        is_seq = model_key in SEQ_MODELS
        scale_y = scale and (is_dl or model_key == "kernel_ridge")

        model_kwargs = dict(kwargs)
        base_seed = model_kwargs.pop("random_state", self.random_state)
        if (1.0 / (n_permutations + 1.0)) >= alpha:
            warnings.warn(
                f"n_permutations={n_permutations} cannot yield p_value < alpha={alpha} "
                f"(minimum achievable p_value={1.0 / (n_permutations + 1.0):.4f}).",
                UserWarning,
            )
        clean_backend(clear_tf=is_dl)

        if isinstance(lag, str) and lag.lower() == "auto":
            lag = _select_lag_panel(
                y, x, entity_id, time, z, model_key, is_seq, is_dl,
                max_lag, test_size, entity_effects, base_seed, scale, scale_y, model_kwargs
            )

        entities = split_panel_entities(
            y=y, x=x, entity_id=entity_id, time=time,
            lag=lag, z=z, test_size=test_size, entity_effects=entity_effects,
        )
        X_f_tr, X_f_te, X_r_tr, X_r_te, y_tr, y_te, te_slices = build_panel_matrices(
            entities, lag=lag, sequential=is_seq, entity_effects=entity_effects, permute_x=False, return_slices=True
        )

        pred_r = _fit_and_predict(
            model_key, X_r_tr, X_r_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, **model_kwargs
        )
        mse_r, mses_r_ent = _compute_mse(y_te, pred_r, te_slices=te_slices, weighting=weighting)
        if mses_r_ent is None:
            mses_r_ent = [float(mean_squared_error(y_te[a:b], pred_r[a:b])) for a, b in te_slices]
        clean_backend(clear_tf=is_dl)

        pred_f = _fit_and_predict(
            model_key, X_f_tr, X_f_te, y_tr, seed=base_seed, scale=scale, scale_y=scale_y, **model_kwargs
        )
        mse_f, mses_f_ent = _compute_mse(y_te, pred_f, te_slices=te_slices, weighting=weighting)
        if mses_f_ent is None:
            mses_f_ent = [float(mean_squared_error(y_te[a:b], pred_f[a:b])) for a, b in te_slices]
        clean_backend(clear_tf=is_dl)

        obs_stat = (mse_r - mse_f) / (mse_r + 1e-12)
        entity_improved_ratio = float(np.mean([mf < mr for mf, mr in zip(mses_f_ent, mses_r_ent)]))

        p_stats = []
        for i in range(n_permutations):
            X_fp_tr, X_fp_te, _, _, _, _ = build_panel_matrices(
                entities, lag=lag, sequential=is_seq, entity_effects=entity_effects,
                permute_x=True, block_size=block_size, rng=self.rng, bootstrap_type=bootstrap_type
            )
            pred_p = _fit_and_predict(
                model_key, X_fp_tr, X_fp_te, y_tr,
                seed=base_seed + i + 1, scale=scale, scale_y=scale_y, **model_kwargs
            )
            mse_p, _ = _compute_mse(y_te, pred_p, te_slices=te_slices, weighting=weighting)
            p_stats.append((mse_r - mse_p) / (mse_r + 1e-12))
            clean_backend(clear_tf=is_dl)

        p_stats = np.asarray(p_stats, dtype=np.float64)
        p_val = (np.sum(p_stats >= obs_stat) + 1.0) / (n_permutations + 1.0)
        null_mean = float(np.mean(p_stats))
        null_std = float(np.std(p_stats))
        z_score = float((obs_stat - null_mean) / (null_std + 1e-12))

        return {
            "p_value": float(p_val),
            "is_causal": bool(p_val < alpha),
            "observed_statistic": float(obs_stat),
            "z_score": z_score,
            "null_mean": null_mean,
            "null_std": null_std,
            "mse_full": mse_f,
            "mse_restricted": mse_r,
            "entity_improved_ratio": entity_improved_ratio,
            "model_type": model_key,
            "lag": int(lag),
            "bootstrap_type": bootstrap_type,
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
        if c_xy and c_yx:
            summary = "bidirectional"
        elif c_xy:
            summary = "x_causes_y"
        elif c_yx:
            summary = "y_causes_x"
        else:
            summary = "no_causality"
        return {"x_to_y": res_xy, "y_to_x": res_yx, "relationship": summary}

    def causality_network(self, df, entity_col, time_col=None, variables=None, conditional=True, alpha=0.05, fdr=True, **kwargs):
        cols = list(variables) if variables is not None else [c for c in df.columns if c not in (entity_col, time_col)]
        ent = df[entity_col].to_numpy()
        t_arr = df[time_col].to_numpy() if time_col is not None else None
        records = []
        for src in cols:
            for tgt in cols:
                if src == tgt:
                    continue
                others = [c for c in cols if c not in (src, tgt)]
                z_mat = df[others].to_numpy() if (conditional and len(others) > 0) else None
                res = self.run_test(y=df[tgt].to_numpy(), x=df[src].to_numpy(), entity_id=ent, time=t_arr, z=z_mat, alpha=alpha, **kwargs)
                records.append({
                    "source": src,
                    "target": tgt,
                    "p_value": res["p_value"],
                    "observed_statistic": res["observed_statistic"],
                    "z_score": res["z_score"],
                    "entity_improved_ratio": res["entity_improved_ratio"],
                    "lag": res["lag"],
                })
        out = pd.DataFrame(records)
        if len(out) > 0:
            out["p_value_fdr"] = benjamini_hochberg(out["p_value"].to_numpy()) if fdr else out["p_value"]
            out["is_causal"] = out["p_value"] < alpha
            out["is_causal_fdr"] = out["p_value_fdr"] < alpha
        return out


class ConditionalPanelCausalityTest(PanelCausalityTest):
    """Conditional Nonlinear Granger Causality for Panel Data (X -> Y | Z)."""

    def run_test(self, y, x, entity_id, z, time=None, lag=2, model_type="mlp", **kwargs):
        if z is None:
            raise ValueError("Conditioning variable Z is required")
        return super().run_test(
            y=y, x=x, entity_id=entity_id, time=time, z=z, lag=lag, model_type=model_type, **kwargs
        )

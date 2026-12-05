import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def to_2d_array(arr, name="variable", dtype=np.float64):
    """Convert one- or two-dimensional numeric data to a finite floating array.

    Float64 is the default to avoid silently discarding precision. Set dtype
    explicitly when memory constraints justify lower precision.
    """
    if arr is None:
        return None
    if isinstance(arr, (pd.Series, pd.DataFrame)):
        arr = arr.to_numpy()
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise TypeError("dtype must be a floating-point NumPy dtype.")
    arr = np.asarray(arr, dtype=dtype)
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim > 2:
        raise ValueError(f"{name} must be 1D or 2D. Shape received: {arr.shape}")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr


def validate_target_1d(y_2d):
    if y_2d.shape[1] != 1:
        raise ValueError(f"Target y must be 1D or (n, 1). Received {y_2d.shape}.")


def default_block_size(n, lag=1):
    if n < 4:
        return 1
    bs = max(int(lag) + 1, int(np.ceil(n ** (1.0 / 3.0))))
    return min(bs, max(2, n // 2))


def _stationary_indices(rng, n, mean_block_length):
    """Generate stationary-bootstrap indices using vectorized block assembly."""
    if n < 1:
        return np.empty(0, dtype=np.int64)
    jump_probability = 1.0 / float(mean_block_length)
    starts_at = np.flatnonzero(rng.random(max(n - 1, 0)) < jump_probability) + 1
    boundaries = np.concatenate(([0], starts_at, [n]))
    lengths = np.diff(boundaries)
    starts = rng.integers(0, n, size=len(lengths))
    chunks = [
        (start + np.arange(length, dtype=np.int64)) % n
        for start, length in zip(starts, lengths)
    ]
    return np.concatenate(chunks)


def block_permutation(arr, block_size=None, rng=None, lag=1, bootstrap_type="circular"):
    """Resample rows using circular-block or stationary-bootstrap indices."""
    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(arr)
    if arr.ndim == 0:
        raise ValueError("arr must have at least one dimension.")
    n = arr.shape[0]
    if n == 0:
        raise ValueError("Cannot resample an empty array.")
    if block_size is None:
        block_size = default_block_size(n, lag=lag)
    if isinstance(block_size, bool) or int(block_size) != block_size or int(block_size) < 1:
        raise ValueError("block_size must be a positive integer.")
    block_size = min(int(block_size), n)
    btype = str(bootstrap_type).lower()
    if btype not in {"circular", "stationary"}:
        raise ValueError("bootstrap_type must be 'circular' or 'stationary'")
    if block_size <= 1 or n <= 2:
        return arr[rng.permutation(n)]
    if btype == "circular":
        n_blocks = int(np.ceil(n / block_size))
        starts = rng.integers(0, n, size=n_blocks)
        offsets = np.arange(block_size, dtype=np.int64)
        indices = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
    else:
        indices = _stationary_indices(rng, n, block_size)
    return arr[indices]


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0.0, 1.0)
    adj = np.empty_like(q)
    adj[order] = q
    return adj


def _build_conditioning_design(y_2d, z_2d, lag):
    n = len(y_2d)
    y_pad = np.vstack([np.repeat(y_2d[:1], lag, axis=0), y_2d])
    z_pad = np.vstack([np.repeat(z_2d[:1], lag, axis=0), z_2d])
    rows = []
    for t in range(n):
        tp = t + lag
        rows.append(np.concatenate([z_pad[tp], z_pad[tp - lag : tp].flatten(), y_pad[tp - lag : tp].flatten()]))
    return np.asarray(rows, dtype=np.float64)


def _make_residualizer(seed=42):
    return HistGradientBoostingRegressor(
        max_iter=50, max_depth=4, learning_rate=0.08, l2_regularization=1.0, random_state=seed
    )


def fit_conditional_residualizer(y_2d, x_2d, z_2d, lag, raw_split, seed=42):
    C = _build_conditioning_design(y_2d, z_2d, lag)
    C_tr, C_te = C[:raw_split], C[raw_split:]
    x_tr, x_te = x_2d[:raw_split], x_2d[raw_split:]
    d_x = x_2d.shape[1]
    x_hat_tr = np.zeros_like(x_tr, dtype=np.float32)
    x_hat_te = np.zeros_like(x_te, dtype=np.float32)
    n_splits = min(5, max(2, raw_split // 8))
    for j in range(d_x):
        if raw_split >= 16 and n_splits >= 2:
            for tr_i, val_i in KFold(n_splits=n_splits, shuffle=False).split(C_tr):
                m_cv = _make_residualizer(seed=seed + j)
                m_cv.fit(C_tr[tr_i], x_tr[tr_i, j])
                x_hat_tr[val_i, j] = m_cv.predict(C_tr[val_i]).astype(np.float32)
        else:
            m_cv = _make_residualizer(seed=seed + j)
            m_cv.fit(C_tr, x_tr[:, j])
            x_hat_tr[:, j] = m_cv.predict(C_tr).astype(np.float32)
        m_full = _make_residualizer(seed=seed + j)
        m_full.fit(C_tr, x_tr[:, j])
        x_hat_te[:, j] = m_full.predict(C_te).astype(np.float32)
    return {"x_hat_tr": x_hat_tr, "u_tr": x_tr - x_hat_tr, "x_hat_te": x_hat_te, "u_te": x_te - x_hat_te}


def sample_residual_conditional_x(resid_info, block_size=None, rng=None, lag=1, bootstrap_type="circular"):
    u_tr_p = block_permutation(resid_info["u_tr"], block_size=block_size, rng=rng, lag=lag, bootstrap_type=bootstrap_type)
    u_te_p = block_permutation(resid_info["u_te"], block_size=block_size, rng=rng, lag=lag, bootstrap_type=bootstrap_type)
    return np.vstack([resid_info["x_hat_tr"] + u_tr_p, resid_info["x_hat_te"] + u_te_p])


def build_knn_plan(W, k=7, theiler=1):
    W = np.asarray(W, dtype=np.float64)
    m = len(W)
    if m < 2:
        raise ValueError("KNN conditional resampling needs at least two observations.")
    if isinstance(k, bool) or int(k) != k or int(k) < 1:
        raise ValueError("knn_k must be a positive integer.")
    if isinstance(theiler, bool) or int(theiler) != theiler or int(theiler) < 0:
        raise ValueError("theiler must be a non-negative integer.")
    W_flat = StandardScaler().fit_transform(W.reshape(m, -1))
    n_nb = min(m, int(k) + 2 * int(theiler) + 2)
    _, idx = NearestNeighbors(n_neighbors=n_nb, metric="euclidean").fit(W_flat).kneighbors(W_flat)
    nbrs = []
    for i in range(m):
        cand = [int(j) for j in idx[i] if abs(int(j) - i) > theiler][:k]
        if not cand:
            cand = [int(j) for j in idx[i] if int(j) != i][:k] or [i]
        nbrs.append(cand)
    return nbrs


def sample_knn_permutation(nbrs, rng):
    m = len(nbrs)
    perm = np.empty(m, dtype=np.int64)
    used = np.zeros(m, dtype=bool)
    for i in rng.permutation(m):
        cands = [j for j in nbrs[i] if not used[j]]
        if cands:
            chosen = cands[int(rng.integers(len(cands)))]
        else:
            avail = np.flatnonzero(~used)
            chosen = int(avail[int(rng.integers(len(avail)))])
        perm[i] = chosen
        used[chosen] = True
    return perm


def apply_knn_x_swap(X_f, perm_idx, lag, d_x, sequential=False):
    X_fp = X_f.copy()
    if sequential:
        X_fp[:, :, 1 : 1 + d_x] = X_f[perm_idx, :, 1 : 1 + d_x]
    else:
        X_fp[:, lag : lag + lag * d_x] = X_f[perm_idx, lag : lag + lag * d_x]
    return X_fp


def prepare_data(y, x, lag=1, z=None):
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
        raise ValueError(f"lag must be a positive integer. Received {lag!r}")
    y_2d, x_2d = to_2d_array(y, "y"), to_2d_array(x, "x")
    validate_target_1d(y_2d)
    z_2d = to_2d_array(z, "z") if z is not None else None
    n = len(y_2d)
    if len(x_2d) != n or (z_2d is not None and len(z_2d) != n):
        raise ValueError("Time series length mismatch")
    if n <= lag:
        raise ValueError(f"Sample size {n} must be greater than lag {lag}")
    X_full, X_restr, y_target = [], [], []
    for t in range(lag, n):
        yp, xp = y_2d[t - lag : t].flatten(), x_2d[t - lag : t].flatten()
        if z_2d is not None:
            zp = z_2d[t - lag : t].flatten()
            X_full.append(np.concatenate([yp, xp, zp]))
            X_restr.append(np.concatenate([yp, zp]))
        else:
            X_full.append(np.concatenate([yp, xp]))
            X_restr.append(yp)
        y_target.append(y_2d[t, 0])
    return np.array(X_full, dtype=np.float32), np.array(X_restr, dtype=np.float32), np.array(y_target, dtype=np.float32)


def prepare_sequential_data(y, x, lag=1, z=None):
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
        raise ValueError(f"lag must be a positive integer. Received {lag!r}")
    y_2d, x_2d = to_2d_array(y, "y"), to_2d_array(x, "x")
    validate_target_1d(y_2d)
    z_2d = to_2d_array(z, "z") if z is not None else None
    n = len(y_2d)
    if len(x_2d) != n or (z_2d is not None and len(z_2d) != n):
        raise ValueError("Time series dimension mismatch")
    if n <= lag:
        raise ValueError(f"Sample size {n} must be greater than lag {lag}")
    X_full, X_restr, y_target = [], [], []
    for t in range(lag, n):
        yp, xp = y_2d[t - lag : t], x_2d[t - lag : t]
        if z_2d is not None:
            zp = z_2d[t - lag : t]
            X_full.append(np.hstack([yp, xp, zp]))
            X_restr.append(np.hstack([yp, zp]))
        else:
            X_full.append(np.hstack([yp, xp]))
            X_restr.append(yp)
        y_target.append(y_2d[t, 0])
    return np.array(X_full, dtype=np.float32), np.array(X_restr, dtype=np.float32), np.array(y_target, dtype=np.float32)


def split_panel_entities(y, x, entity_id, time=None, lag=2, z=None, test_size=0.2, entity_effects="demean"):
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
        raise ValueError(f"lag must be a positive integer. Received {lag!r}")
    if entity_effects not in ("demean", "dummies", "none"):
        raise ValueError("entity_effects must be 'demean', 'dummies', or 'none'")
    if not np.isfinite(test_size) or not 0.0 < float(test_size) < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")
    y_2d, x_2d = to_2d_array(y, "y"), to_2d_array(x, "x")
    validate_target_1d(y_2d)
    z_2d = to_2d_array(z, "z") if z is not None else None
    ent_arr = np.asarray(entity_id).reshape(-1)
    n_total = len(y_2d)
    if len(x_2d) != n_total or len(ent_arr) != n_total:
        raise ValueError("y, x, and entity_id must have the same number of rows")
    if z_2d is not None and len(z_2d) != n_total:
        raise ValueError("z must have the same number of rows as y")
    time_arr = None
    if time is not None:
        time_arr = np.asarray(time).reshape(-1)
        if len(time_arr) != n_total:
            raise ValueError("time must have the same number of rows as y")
    _, first_idx = np.unique(ent_arr, return_index=True)
    unique_entities = ent_arr[np.sort(first_idx)]
    n_entities = len(unique_entities)
    entities, total_tr, total_te = [], 0, 0
    for e_idx, eid in enumerate(unique_entities):
        idx = np.where(ent_arr == eid)[0]
        if time_arr is not None:
            entity_times = time_arr[idx]
            if pd.isna(entity_times).any():
                raise ValueError(f"time contains missing values for entity {eid!r}.")
            if pd.Index(entity_times).has_duplicates:
                raise ValueError(f"time values must be unique within entity {eid!r}.")
            idx = idx[np.argsort(entity_times, kind="mergesort")]
        y_e, x_e = y_2d[idx].copy(), x_2d[idx].copy()
        z_e = z_2d[idx].copy() if z_2d is not None else None
        t_e = len(y_e)
        if t_e <= lag + 1:
            raise ValueError(f"Entity '{eid}' has {t_e} rows; needs >= {lag + 2}.")
        m_e = t_e - lag
        split_e = int(m_e * (1.0 - test_size))
        if split_e < 1 or (m_e - split_e) < 1:
            raise ValueError(f"Entity '{eid}' too short ({m_e}) for test_size={test_size}.")
        if entity_effects == "demean":
            tr_end = lag + split_e
            y_e -= y_e[:tr_end].mean(axis=0, keepdims=True)
            x_e -= x_e[:tr_end].mean(axis=0, keepdims=True)
            if z_e is not None:
                z_e -= z_e[:tr_end].mean(axis=0, keepdims=True)
        total_tr += split_e
        total_te += m_e - split_e
        entities.append({
            "entity_id": eid, "entity_idx": e_idx, "n_entities": n_entities,
            "y": y_e, "x": x_e, "z": z_e, "split": split_e,
        })
    if total_tr < 5 or total_te < 5:
        raise ValueError(f"Pooled panel train ({total_tr}) or test ({total_te}) too small.")
    return entities


def attach_panel_conditional_residuals(entities, lag, entity_effects="demean", seed=42):
    if entities[0]["z"] is None:
        return
    n_entities = entities[0]["n_entities"]
    use_dummies = entity_effects == "dummies"
    n_folds = 5
    C_tr_list, C_te_list, x_tr_list, fold_list, tr_slices = [], [], [], [], []
    cursor = 0
    for ent in entities:
        raw_sp = lag + ent["split"]
        C_e = _build_conditioning_design(ent["y"], ent["z"], lag)
        if use_dummies:
            dum = np.zeros((len(C_e), n_entities), dtype=np.float32)
            dum[:, ent["entity_idx"]] = 1.0
            C_e = np.hstack([C_e, dum])
        C_tr_list.append(C_e[:raw_sp]); C_te_list.append(C_e[raw_sp:])
        x_tr_list.append(ent["x"][:raw_sp])
        tr_slices.append((cursor, cursor + raw_sp)); cursor += raw_sp
        f_e = np.empty(raw_sp, dtype=np.int64)
        for fk, idxs in enumerate(np.array_split(np.arange(raw_sp), min(n_folds, max(2, raw_sp)))):
            f_e[idxs] = fk
        fold_list.append(f_e)
    C_tr_all, x_tr_all, folds_all = np.vstack(C_tr_list), np.vstack(x_tr_list), np.concatenate(fold_list)
    d_x = x_tr_all.shape[1]
    x_hat_tr_all = np.zeros_like(x_tr_all, dtype=np.float32)
    for j in range(d_x):
        for fk in range(n_folds):
            val_m = folds_all == fk
            if not val_m.any() or not (~val_m).any():
                continue
            m_cv = _make_residualizer(seed=seed + j)
            m_cv.fit(C_tr_all[~val_m], x_tr_all[~val_m, j])
            x_hat_tr_all[val_m, j] = m_cv.predict(C_tr_all[val_m]).astype(np.float32)
        m_full = _make_residualizer(seed=seed + j)
        m_full.fit(C_tr_all, x_tr_all[:, j])
        for ent, C_te_e in zip(entities, C_te_list):
            if "_x_hat_te" not in ent:
                ent["_x_hat_te"] = np.zeros((len(C_te_e), d_x), dtype=np.float32)
            ent["_x_hat_te"][:, j] = m_full.predict(C_te_e).astype(np.float32)
    for ent, (a, b) in zip(entities, tr_slices):
        raw_sp = lag + ent["split"]
        xh_tr, xh_te = x_hat_tr_all[a:b], ent.pop("_x_hat_te")
        ent["resid_info"] = {
            "x_hat_tr": xh_tr, "u_tr": ent["x"][:raw_sp] - xh_tr,
            "x_hat_te": xh_te, "u_te": ent["x"][raw_sp:] - xh_te,
        }


def build_panel_matrices(
    entities, lag=2, sequential=False, entity_effects="demean", permute_x=False,
    block_size=None, rng=None, bootstrap_type="circular", conditional_null="unconditional", return_slices=False,
):
    Xf_tr_l, Xf_te_l, Xr_tr_l, Xr_te_l, y_tr_l, y_te_l = [], [], [], [], [], []
    te_slices, tr_slices = [], []
    te_cursor, tr_cursor = 0, 0
    n_entities = entities[0]["n_entities"]
    use_dummies = entity_effects == "dummies"
    for ent in entities:
        y_e = ent["y"]
        if permute_x:
            if conditional_null == "residual" and "resid_info" in ent:
                x_e = sample_residual_conditional_x(ent["resid_info"], block_size=block_size, rng=rng, lag=lag, bootstrap_type=bootstrap_type)
            else:
                x_e = block_permutation(ent["x"], block_size=block_size, rng=rng, lag=lag, bootstrap_type=bootstrap_type)
        else:
            x_e = ent["x"]
        z_e, split_e = ent["z"], ent["split"]
        if sequential:
            Xf_e, Xr_e, yt_e = prepare_sequential_data(y_e, x_e, lag=lag, z=z_e)
            if use_dummies:
                dummy = np.zeros((len(yt_e), lag, n_entities), dtype=np.float32)
                dummy[:, :, ent["entity_idx"]] = 1.0
                Xf_e = np.concatenate([Xf_e, dummy], axis=2)
                Xr_e = np.concatenate([Xr_e, dummy], axis=2)
        else:
            Xf_e, Xr_e, yt_e = prepare_data(y_e, x_e, lag=lag, z=z_e)
            if use_dummies:
                dummy = np.zeros((len(yt_e), n_entities), dtype=np.float32)
                dummy[:, ent["entity_idx"]] = 1.0
                Xf_e = np.hstack([Xf_e, dummy])
                Xr_e = np.hstack([Xr_e, dummy])
        n_te_e = len(yt_e) - split_e
        tr_slices.append((tr_cursor, tr_cursor + split_e))
        te_slices.append((te_cursor, te_cursor + n_te_e))
        tr_cursor += split_e
        te_cursor += n_te_e
        Xf_tr_l.append(Xf_e[:split_e]); Xf_te_l.append(Xf_e[split_e:])
        Xr_tr_l.append(Xr_e[:split_e]); Xr_te_l.append(Xr_e[split_e:])
        y_tr_l.append(yt_e[:split_e]); y_te_l.append(yt_e[split_e:])
    out = (
        np.concatenate(Xf_tr_l, axis=0), np.concatenate(Xf_te_l, axis=0),
        np.concatenate(Xr_tr_l, axis=0), np.concatenate(Xr_te_l, axis=0),
        np.concatenate(y_tr_l, axis=0), np.concatenate(y_te_l, axis=0),
    )
    return (*out, tr_slices, te_slices) if return_slices else out

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def to_2d_array(arr, name="variable"):
    if arr is None:
        return None
    if isinstance(arr, (pd.Series, pd.DataFrame)):
        arr = arr.to_numpy()
    arr = np.asarray(arr, dtype=np.float32)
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
        raise ValueError(f"Target variable y must be 1D or (n, 1). Received {y_2d.shape}.")


def default_block_size(n, lag=1):
    if n < 4:
        return 1
    bs = max(int(lag) + 1, int(np.ceil(n ** (1.0 / 3.0))))
    return min(bs, max(2, n // 2))


def block_permutation(arr, block_size=None, rng=None, lag=1, bootstrap_type="circular"):
    if rng is None:
        rng = np.random.default_rng()
    n = arr.shape[0]
    if block_size is None:
        block_size = default_block_size(n, lag=lag)
    if block_size <= 1 or n <= 2:
        return rng.permutation(arr)

    block_size = min(int(block_size), n)
    btype = bootstrap_type.lower()
    if btype == "circular":
        n_blocks = int(np.ceil(n / block_size))
        starts = rng.integers(0, n, size=n_blocks)
        resampled = np.empty(n_blocks * block_size, dtype=np.int64)
        offsets = np.arange(block_size, dtype=np.int64)
        for i, s in enumerate(starts):
            resampled[i * block_size : (i + 1) * block_size] = (s + offsets) % n
        return arr[resampled[:n]]
    elif btype == "stationary":
        p_jump = 1.0 / float(block_size)
        idx = np.empty(n, dtype=np.int64)
        idx[0] = rng.integers(0, n)
        u = rng.random(n)
        jumps = rng.integers(0, n, size=n)
        for t in range(1, n):
            idx[t] = jumps[t] if u[t] < p_jump else (idx[t - 1] + 1) % n
        return arr[idx]
    raise ValueError("bootstrap_type must be 'circular' or 'stationary'")


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    adjusted = np.empty_like(q)
    adjusted[order] = q
    return adjusted


def _build_conditioning_design(y_2d, z_2d, lag):
    n = len(y_2d)
    y_pad = np.vstack([np.repeat(y_2d[:1], lag, axis=0), y_2d])
    z_pad = np.vstack([np.repeat(z_2d[:1], lag, axis=0), z_2d])
    rows = []
    for t in range(n):
        tp = t + lag
        rows.append(np.concatenate([z_pad[tp], z_pad[tp - lag : tp].flatten(), y_pad[tp - lag : tp].flatten()]))
    return np.asarray(rows, dtype=np.float32)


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
            kf = KFold(n_splits=n_splits, shuffle=False)
            for tr_i, val_i in kf.split(C_tr):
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

    return {
        "x_hat_tr": x_hat_tr,
        "u_tr": x_tr - x_hat_tr,
        "x_hat_te": x_hat_te,
        "u_te": x_te - x_hat_te,
    }


def sample_residual_conditional_x(resid_info, block_size=None, rng=None, lag=1, bootstrap_type="circular"):
    u_tr_p = block_permutation(resid_info["u_tr"], block_size=block_size, rng=rng, lag=lag, bootstrap_type=bootstrap_type)
    u_te_p = block_permutation(resid_info["u_te"], block_size=block_size, rng=rng, lag=lag, bootstrap_type=bootstrap_type)
    return np.vstack([resid_info["x_hat_tr"] + u_tr_p, resid_info["x_hat_te"] + u_te_p])


def build_knn_plan(W, k=7, theiler=1):
    m = len(W)
    W_flat = StandardScaler().fit_transform(W.reshape(m, -1))
    n_nb = min(m, int(k) + 2 * int(theiler) + 2)
    nn = NearestNeighbors(n_neighbors=n_nb, metric="euclidean").fit(W_flat)
    _, idx = nn.kneighbors(W_flat)
    nbrs = []
    for i in range(m):
        cand = [int(j) for j in idx[i] if abs(int(j) - i) > theiler][:k]
        if not cand:
            cand = [int(j) for j in idx[i] if int(j) != i][:k]
        if not cand:
            cand = [i]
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
    if lag < 1:
        raise ValueError(f"lag must be >= 1. Received {lag}")
    y_2d = to_2d_array(y, "y")
    validate_target_1d(y_2d)
    x_2d = to_2d_array(x, "x")
    z_2d = to_2d_array(z, "z") if z is not None else None
    n = len(y_2d)
    if len(x_2d) != n or (z_2d is not None and len(z_2d) != n):
        raise ValueError("Time series length mismatch")
    if n <= lag:
        raise ValueError(f"Sample size {n} must be greater than lag {lag}")
    X_full, X_restr, y_target = [], [], []
    for t in range(lag, n):
        y_past = y_2d[t - lag : t].flatten()
        x_past = x_2d[t - lag : t].flatten()
        if z_2d is not None:
            z_past = z_2d[t - lag : t].flatten()
            X_full.append(np.concatenate([y_past, x_past, z_past]))
            X_restr.append(np.concatenate([y_past, z_past]))
        else:
            X_full.append(np.concatenate([y_past, x_past]))
            X_restr.append(y_past)
        y_target.append(y_2d[t, 0])
    return np.array(X_full, dtype=np.float32), np.array(X_restr, dtype=np.float32), np.array(y_target, dtype=np.float32)


def prepare_sequential_data(y, x, lag=1, z=None):
    if lag < 1:
        raise ValueError(f"lag must be >= 1. Received {lag}")
    y_2d = to_2d_array(y, "y")
    validate_target_1d(y_2d)
    x_2d = to_2d_array(x, "x")
    z_2d = to_2d_array(z, "z") if z is not None else None
    n = len(y_2d)
    if len(x_2d) != n or (z_2d is not None and len(z_2d) != n):
        raise ValueError("Time series dimension mismatch")
    if n <= lag:
        raise ValueError(f"Sample size {n} must be greater than lag {lag}")
    X_full, X_restr, y_target = [], [], []
    for t in range(lag, n):
        y_p = y_2d[t - lag : t]
        x_p = x_2d[t - lag : t]
        if z_2d is not None:
            z_p = z_2d[t - lag : t]
            X_full.append(np.hstack([y_p, x_p, z_p]))
            X_restr.append(np.hstack([y_p, z_p]))
        else:
            X_full.append(np.hstack([y_p, x_p]))
            X_restr.append(y_p)
        y_target.append(y_2d[t, 0])
    return np.array(X_full, dtype=np.float32), np.array(X_restr, dtype=np.float32), np.array(y_target, dtype=np.float32)


def split_panel_entities(y, x, entity_id, time=None, lag=2, z=None, test_size=0.2, entity_effects="demean"):
    if lag < 1:
        raise ValueError(f"lag must be >= 1. Received {lag}")
    if entity_effects not in ("demean", "dummies", "none"):
        raise ValueError("entity_effects must be 'demean', 'dummies', or 'none'")
    y_2d = to_2d_array(y, "y")
    validate_target_1d(y_2d)
    x_2d = to_2d_array(x, "x")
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
    entities = []
    total_tr, total_te = 0, 0
    for e_idx, eid in enumerate(unique_entities):
        idx = np.where(ent_arr == eid)[0]
        if time_arr is not None:
            idx = idx[np.argsort(time_arr[idx], kind="mergesort")]
        y_e, x_e = y_2d[idx].copy(), x_2d[idx].copy()
        z_e = z_2d[idx].copy() if z_2d is not None else None
        t_e = len(y_e)
        if t_e <= lag + 1:
            raise ValueError(f"Entity '{eid}' has {t_e} rows; needs >= {lag + 2} for lag={lag}.")
        m_e = t_e - lag
        split_e = int(m_e * (1.0 - test_size))
        if split_e < 1 or (m_e - split_e) < 1:
            raise ValueError(f"Entity '{eid}' too short ({m_e}) for test_size={test_size}.")
        if entity_effects == "demean":
            tr_end = lag + split_e
            y_e = y_e - y_e[:tr_end].mean(axis=0, keepdims=True)
            x_e = x_e - x_e[:tr_end].mean(axis=0, keepdims=True)
            if z_e is not None:
                z_e = z_e - z_e[:tr_end].mean(axis=0, keepdims=True)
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
        C_tr_list.append(C_e[:raw_sp])
        C_te_list.append(C_e[raw_sp:])
        x_tr_list.append(ent["x"][:raw_sp])
        tr_slices.append((cursor, cursor + raw_sp))
        cursor += raw_sp
        f_e = np.empty(raw_sp, dtype=np.int64)
        k_eff = min(n_folds, max(2, raw_sp))
        for fk, idxs in enumerate(np.array_split(np.arange(raw_sp), k_eff)):
            f_e[idxs] = fk
        fold_list.append(f_e)
    C_tr_all = np.vstack(C_tr_list)
    x_tr_all = np.vstack(x_tr_list)
    folds_all = np.concatenate(fold_list)
    d_x = x_tr_all.shape[1]
    x_hat_tr_all = np.zeros_like(x_tr_all, dtype=np.float32)
    for j in range(d_x):
        for fk in range(n_folds):
            val_m = folds_all == fk
            tr_m = ~val_m
            if not val_m.any() or not tr_m.any():
                continue
            m_cv = _make_residualizer(seed=seed + j)
            m_cv.fit(C_tr_all[tr_m], x_tr_all[tr_m, j])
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

import numpy as np
import pandas as pd


def to_2d_array(arr, name="variable"):
    """Convert 1D/2D array-like or pandas object to float32 2D numpy array."""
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
    """Ensure target variable Y has exactly one column."""
    if y_2d.shape[1] != 1:
        raise ValueError(
            f"Target variable y must be 1D or have shape (n, 1). Received {y_2d.shape}."
        )


def default_block_size(n, lag=1):
    """Heuristic expected block length: max(lag + 1, ceil(n^(1/3)))."""
    if n < 4:
        return 1
    bs = max(int(lag) + 1, int(np.ceil(n ** (1.0 / 3.0))))
    return min(bs, max(2, n // 2))


def block_permutation(arr, block_size=None, rng=None, lag=1, bootstrap_type="circular"):
    """
    Resample time series preserving short-range serial correlation.
    bootstrap_type: 'circular' (fixed block length) or 'stationary' (Politis-Romano geometric).
    Pass block_size=1 for standard i.i.d. row permutation.
    """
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
    else:
        raise ValueError("bootstrap_type must be 'circular' or 'stationary'")


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg False Discovery Rate (FDR) p-value adjustment."""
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


def prepare_data(y, x, lag=1, z=None):
    """Build lagged tabular matrices (X_full, X_restr, y_target)."""
    if lag < 1:
        raise ValueError(f"lag must be >= 1. Received {lag}")
    y_2d = to_2d_array(y, "y")
    validate_target_1d(y_2d)
    x_2d = to_2d_array(x, "x")
    z_2d = to_2d_array(z, "z") if z is not None else None

    n = len(y_2d)
    if len(x_2d) != n:
        raise ValueError("X and Y length mismatch")
    if z_2d is not None and len(z_2d) != n:
        raise ValueError("Z and Y length mismatch")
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

    return (
        np.array(X_full, dtype=np.float32),
        np.array(X_restr, dtype=np.float32),
        np.array(y_target, dtype=np.float32),
    )


def prepare_sequential_data(y, x, lag=1, z=None):
    """Build 3D sequential tensors (samples, lag, features) for LSTM/GRU/CNN/CNN-LSTM."""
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

    return (
        np.array(X_full, dtype=np.float32),
        np.array(X_restr, dtype=np.float32),
        np.array(y_target, dtype=np.float32),
    )


def split_panel_entities(
    y,
    x,
    entity_id,
    time=None,
    lag=2,
    z=None,
    test_size=0.2,
    entity_effects="demean",
):
    """
    Split balanced/unbalanced panel by entity without crossing boundaries,
    applying chronological per-entity splits and leak-free entity fixed effects.
    """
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

        y_e = y_2d[idx].copy()
        x_e = x_2d[idx].copy()
        z_e = z_2d[idx].copy() if z_2d is not None else None

        t_e = len(y_e)
        if t_e <= lag + 1:
            raise ValueError(
                f"Entity '{eid}' has {t_e} rows; needs >= {lag + 2} for lag={lag}."
            )
        m_e = t_e - lag
        split_e = int(m_e * (1.0 - test_size))
        if split_e < 1 or (m_e - split_e) < 1:
            raise ValueError(
                f"Entity '{eid}' has too few lagged samples ({m_e}) for test_size={test_size}."
            )

        if entity_effects == "demean":
            tr_end = lag + split_e
            y_e = y_e - y_e[:tr_end].mean(axis=0, keepdims=True)
            x_e = x_e - x_e[:tr_end].mean(axis=0, keepdims=True)
            if z_e is not None:
                z_e = z_e - z_e[:tr_end].mean(axis=0, keepdims=True)

        total_tr += split_e
        total_te += m_e - split_e
        entities.append(
            {
                "entity_id": eid,
                "entity_idx": e_idx,
                "n_entities": n_entities,
                "y": y_e,
                "x": x_e,
                "z": z_e,
                "split": split_e,
            }
        )

    if total_tr < 5 or total_te < 5:
        raise ValueError(f"Pooled panel train ({total_tr}) or test ({total_te}) too small.")
    return entities


def build_panel_matrices(
    entities,
    lag=2,
    sequential=False,
    entity_effects="demean",
    permute_x=False,
    block_size=None,
    rng=None,
    bootstrap_type="circular",
    return_slices=False,
):
    """Stack train/test matrices across entities; optionally permutes X within each entity."""
    Xf_tr_l, Xf_te_l, Xr_tr_l, Xr_te_l, y_tr_l, y_te_l = [], [], [], [], [], []
    te_slices = []
    te_cursor = 0

    n_entities = entities[0]["n_entities"]
    use_dummies = entity_effects == "dummies"

    for ent in entities:
        y_e = ent["y"]
        x_e = (
            block_permutation(
                ent["x"],
                block_size=block_size,
                rng=rng,
                lag=lag,
                bootstrap_type=bootstrap_type,
            )
            if permute_x
            else ent["x"]
        )
        z_e = ent["z"]
        split_e = ent["split"]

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
        te_slices.append((te_cursor, te_cursor + n_te_e))
        te_cursor += n_te_e

        Xf_tr_l.append(Xf_e[:split_e])
        Xf_te_l.append(Xf_e[split_e:])
        Xr_tr_l.append(Xr_e[:split_e])
        Xr_te_l.append(Xr_e[split_e:])
        y_tr_l.append(yt_e[:split_e])
        y_te_l.append(yt_e[split_e:])

    out = (
        np.concatenate(Xf_tr_l, axis=0),
        np.concatenate(Xf_te_l, axis=0),
        np.concatenate(Xr_tr_l, axis=0),
        np.concatenate(Xr_te_l, axis=0),
        np.concatenate(y_tr_l, axis=0),
        np.concatenate(y_te_l, axis=0),
    )
    return (*out, te_slices) if return_slices else out

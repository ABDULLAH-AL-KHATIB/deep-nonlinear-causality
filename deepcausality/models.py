import gc
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.kernel_ridge import KernelRidge

try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        Input,
        Dense,
        LSTM,
        GRU,
        Conv1D,
        GlobalMaxPooling1D,
        Dropout,
        Add,
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.regularizers import l2
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

DL_MODELS = {"mlp", "res_mlp", "lstm", "gru", "cnn", "cnn_lstm"}
SEQ_MODELS = {"lstm", "gru", "cnn", "cnn_lstm"}

_MODEL_KWARGS = {
    "random_forest": {"n_estimators", "max_depth", "n_jobs"},
    "extra_trees": {"n_estimators", "max_depth", "n_jobs"},
    "gradient_boosting": {"n_estimators", "learning_rate", "max_depth"},
    "hist_gradient_boosting": {"n_estimators", "max_iter", "learning_rate", "max_depth", "l2_regularization"},
    "kernel_ridge": {"kernel", "kr_alpha", "gamma"},
    "xgboost": {"n_estimators", "learning_rate", "max_depth", "n_jobs"},
    "lightgbm": {"n_estimators", "learning_rate", "max_depth", "n_jobs"},
    "mlp": {"learning_rate", "hidden_units", "dropout_rate", "weight_decay", "clipnorm", "epochs", "batch_size", "early_stopping", "validation_split", "patience"},
    "res_mlp": {"learning_rate", "hidden_units", "dropout_rate", "weight_decay", "clipnorm", "epochs", "batch_size", "early_stopping", "validation_split", "patience"},
    "lstm": {"learning_rate", "hidden_units", "dropout_rate", "weight_decay", "clipnorm", "epochs", "batch_size", "early_stopping", "validation_split", "patience"},
    "gru": {"learning_rate", "hidden_units", "dropout_rate", "weight_decay", "clipnorm", "epochs", "batch_size", "early_stopping", "validation_split", "patience"},
    "cnn": {"learning_rate", "hidden_units", "dropout_rate", "weight_decay", "clipnorm", "epochs", "batch_size", "early_stopping", "validation_split", "patience", "kernel_size"},
    "cnn_lstm": {"learning_rate", "hidden_units", "dropout_rate", "weight_decay", "clipnorm", "epochs", "batch_size", "early_stopping", "validation_split", "patience", "kernel_size"},
}


def validate_model_kwargs(model_type, kwargs):
    """Reject unsupported estimator options before fitting begins."""
    key = str(model_type).lower()
    if key not in _MODEL_KWARGS:
        supported = ", ".join(sorted(_MODEL_KWARGS))
        raise ValueError(f"Unknown model_type {model_type!r}. Supported models: {supported}.")
    allowed = _MODEL_KWARGS[key]
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise ValueError(
            f"Unsupported parameters for model_type={key!r}: {unknown}. "
            f"Accepted parameters: {sorted(allowed)}."
        )
    for name in ("n_estimators", "max_iter", "hidden_units", "batch_size", "patience", "kernel_size"):
        if name in kwargs and (isinstance(kwargs[name], bool) or int(kwargs[name]) != kwargs[name] or kwargs[name] < 1):
            raise ValueError(f"{name} must be a positive integer.")
    for name in ("learning_rate", "kr_alpha", "clipnorm"):
        if name in kwargs and (not np.isfinite(kwargs[name]) or kwargs[name] <= 0):
            raise ValueError(f"{name} must be finite and strictly positive.")
    if "dropout_rate" in kwargs and not 0 <= kwargs["dropout_rate"] < 1:
        raise ValueError("dropout_rate must be in [0, 1).")
    if "validation_split" in kwargs and not 0 <= kwargs["validation_split"] < 0.5:
        raise ValueError("validation_split must be in [0, 0.5).")


def _set_tf_seed(seed):
    if TF_AVAILABLE and seed is not None:
        if hasattr(tf.keras.utils, "set_random_seed"):
            tf.keras.utils.set_random_seed(int(seed))
        else:
            tf.random.set_seed(int(seed))


def create_model(model_type, input_shape, **kwargs):
    model_type = model_type.lower()
    seed = kwargs.get("random_state", 42)
    n_jobs = 1 if kwargs.get("_inner_single_thread", False) else kwargs.get("n_jobs", -1)

    if model_type == "random_forest":
        return RandomForestRegressor(n_estimators=kwargs.get("n_estimators", 100), max_depth=kwargs.get("max_depth", None), n_jobs=n_jobs, random_state=seed)
    elif model_type == "extra_trees":
        return ExtraTreesRegressor(n_estimators=kwargs.get("n_estimators", 100), max_depth=kwargs.get("max_depth", None), n_jobs=n_jobs, random_state=seed)
    elif model_type == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=kwargs.get("n_estimators", 100), learning_rate=kwargs.get("learning_rate", 0.05), max_depth=kwargs.get("max_depth", 3), random_state=seed)
    elif model_type == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(max_iter=kwargs.get("max_iter", kwargs.get("n_estimators", 100)), learning_rate=kwargs.get("learning_rate", 0.05), max_depth=kwargs.get("max_depth", None), l2_regularization=kwargs.get("l2_regularization", 0.1), random_state=seed)
    elif model_type == "kernel_ridge":
        return KernelRidge(kernel=kwargs.get("kernel", "rbf"), alpha=kwargs.get("kr_alpha", 1.0), gamma=kwargs.get("gamma", None))
    elif model_type == "xgboost":
        if not XGB_AVAILABLE:
            raise ImportError("Run: pip install xgboost")
        return XGBRegressor(n_estimators=kwargs.get("n_estimators", 100), learning_rate=kwargs.get("learning_rate", 0.05), max_depth=kwargs.get("max_depth", 4), verbosity=0, random_state=seed, n_jobs=n_jobs)
    elif model_type == "lightgbm":
        if not LGBM_AVAILABLE:
            raise ImportError("Run: pip install lightgbm")
        return LGBMRegressor(n_estimators=kwargs.get("n_estimators", 100), learning_rate=kwargs.get("learning_rate", 0.05), max_depth=kwargs.get("max_depth", -1), random_state=seed, n_jobs=n_jobs, verbose=-1)
    elif model_type in DL_MODELS:
        if not TF_AVAILABLE:
            raise ImportError("Run: pip install tensorflow")
        _set_tf_seed(seed)
        lr = kwargs.get("learning_rate", 0.002)
        h = kwargs.get("hidden_units", 64)
        dr = kwargs.get("dropout_rate", 0.1)
        wd = kwargs.get("weight_decay", 1e-4)
        clipnorm = kwargs.get("clipnorm", 1.0)
        reg = l2(wd) if wd and wd > 0 else None
        if model_type == "res_mlp":
            dim = input_shape if isinstance(input_shape, int) else input_shape[0]
            inp = Input(shape=(dim,))
            proj = Dense(h, activation="relu", kernel_regularizer=reg)(inp)
            hid = Dropout(dr)(proj) if dr > 0 else proj
            hid = Dense(h, activation="relu", kernel_regularizer=reg)(hid)
            res = Add()([proj, hid])
            out = Dense(max(8, h // 2), activation="relu", kernel_regularizer=reg)(res)
            m = Model(inputs=inp, outputs=Dense(1)(out))
        else:
            m = Sequential()
            if model_type == "mlp":
                dim = input_shape if isinstance(input_shape, int) else input_shape[0]
                m.add(Input(shape=(dim,)))
                m.add(Dense(h, activation="relu", kernel_regularizer=reg))
                if dr > 0:
                    m.add(Dropout(dr))
                m.add(Dense(max(8, h // 2), activation="relu", kernel_regularizer=reg))
                m.add(Dense(1))
            elif model_type == "lstm":
                m.add(Input(shape=input_shape))
                m.add(LSTM(h, activation="tanh", kernel_regularizer=reg))
                if dr > 0:
                    m.add(Dropout(dr))
                m.add(Dense(1))
            elif model_type == "gru":
                m.add(Input(shape=input_shape))
                m.add(GRU(h, activation="tanh", kernel_regularizer=reg))
                if dr > 0:
                    m.add(Dropout(dr))
                m.add(Dense(1))
            elif model_type == "cnn":
                k_size = max(1, min(kwargs.get("kernel_size", 2), input_shape[0]))
                m.add(Input(shape=input_shape))
                m.add(Conv1D(filters=h, kernel_size=k_size, activation="relu", padding="same", kernel_regularizer=reg))
                m.add(GlobalMaxPooling1D())
                m.add(Dense(max(8, h // 2), activation="relu", kernel_regularizer=reg))
                m.add(Dense(1))
            elif model_type == "cnn_lstm":
                k_size = max(1, min(kwargs.get("kernel_size", 2), input_shape[0]))
                m.add(Input(shape=input_shape))
                m.add(Conv1D(filters=h, kernel_size=k_size, activation="relu", padding="same", kernel_regularizer=reg))
                m.add(LSTM(max(16, h // 2), activation="tanh", kernel_regularizer=reg))
                if dr > 0:
                    m.add(Dropout(dr))
                m.add(Dense(1))
        m.compile(optimizer=Adam(learning_rate=lr, clipnorm=clipnorm), loss="mse")
        return m
    raise ValueError(f"Unknown model type: {model_type}")


def fit_model(model, X_train, y_train, model_type, **kwargs):
    model_type = model_type.lower()
    if model_type not in DL_MODELS:
        model.fit(X_train, y_train)
        return
    epochs = kwargs.get("_override_epochs", kwargs.get("epochs", 30))
    batch_size = kwargs.get("batch_size", 32)
    early_stopping = kwargs.get("early_stopping", True)
    val_split = kwargs.get("validation_split", 0.15)
    fit_kwargs = {"epochs": epochs, "batch_size": batch_size, "verbose": 0}
    if early_stopping and len(X_train) >= 30 and 0.0 < val_split < 0.5:
        fit_kwargs["validation_split"] = val_split
        fit_kwargs["callbacks"] = [EarlyStopping(monitor="val_loss", patience=kwargs.get("patience", 5), restore_best_weights=True)]
    model.fit(X_train, y_train, **fit_kwargs)


def predict_model(model, X_val, model_type, batch_size=2048):
    model_type = model_type.lower()
    if model_type not in DL_MODELS:
        return model.predict(X_val).flatten()
    preds = []
    for i in range(0, len(X_val), batch_size):
        preds.append(model(X_val[i : i + batch_size], training=False).numpy().reshape(-1))
    return np.concatenate(preds, axis=0) if preds else np.empty(0, dtype=np.float32)


def clean_backend(clear_tf=True):
    if clear_tf:
        if TF_AVAILABLE:
            tf.keras.backend.clear_session()
        gc.collect()

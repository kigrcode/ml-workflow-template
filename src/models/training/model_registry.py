from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
)

# Optional imports — gracefully handled if not installed
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


MODEL_REGISTRY = {
    # Baseline linear models
    "logistic_regression": {
        "model": LogisticRegression,
        "task": "classification",
        "default_params": {
            "max_iter": 1000,
            "solver": "lbfgs"
        }
    },
    "linear_regression": {
        "model": LinearRegression,
        "task": "regression",
        "default_params": {
            "n_jobs": -1
        }
    },
    "ridge_regression": {
        "model": Ridge,
        "task": "regression",
        "default_params": {
            "alpha": 1.0
        }
    },
    "lasso_regression": {
        "model": Lasso,
        "task": "regression",
        "default_params": {
            "alpha": 1.0,
            "max_iter": 1000
        }
    },

    # Tree ensembles
    "random_forest_classifier": {
        "model": RandomForestClassifier,
        "task": "classification",
        "default_params": {
            "n_estimators": 300,
            "max_depth": None,
            "n_jobs": -1
        }
    },
    "random_forest_regressor": {
        "model": RandomForestRegressor,
        "task": "regression",
        "default_params": {
            "n_estimators": 300,
            "max_depth": None,
            "n_jobs": -1
        }
    },
    "extra_trees_classifier": {
        "model": ExtraTreesClassifier,
        "task": "classification",
        "default_params": {
            "n_estimators": 300,
            "max_depth": None,
            "n_jobs": -1
        }
    },
    "extra_trees_regressor": {
        "model": ExtraTreesRegressor,
        "task": "regression",
        "default_params": {
            "n_estimators": 300,
            "max_depth": None,
            "n_jobs": -1
        }
    },
}

# Conditionally add boosted models
if XGBOOST_AVAILABLE:
    MODEL_REGISTRY["xgboost_classifier"] = {
        "model": XGBClassifier,
        "task": "classification",
        "default_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "n_jobs": -1
        }
    }
    MODEL_REGISTRY["xgboost_regressor"] = {
        "model": XGBRegressor,
        "task": "regression",
        "default_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "n_jobs": -1
        }
    }

if LIGHTGBM_AVAILABLE:
    MODEL_REGISTRY["lightgbm_classifier"] = {
        "model": LGBMClassifier,
        "task": "classification",
        "default_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "verbose": -1
        }
    }
    MODEL_REGISTRY["lightgbm_regressor"] = {
        "model": LGBMRegressor,
        "task": "regression",
        "default_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "verbose": -1
        }
    }

if CATBOOST_AVAILABLE:
    MODEL_REGISTRY["catboost_classifier"] = {
        "model": CatBoostClassifier,
        "task": "classification",
        "default_params": {
            "iterations": 300,
            "learning_rate": 0.05,
            "depth": 6,
            "verbose": 0
        }
    }
    MODEL_REGISTRY["catboost_regressor"] = {
        "model": CatBoostRegressor,
        "task": "regression",
        "default_params": {
            "iterations": 300,
            "learning_rate": 0.05,
            "depth": 6,
            "verbose": 0
        }
    }

def apply_thread_setting(params, model_class, n_jobs):
    """Return a copy of params with the thread setting applied, if any."""
    if n_jobs is None:
        return params

    new_params = dict(params)
    name = model_class.__name__

    if "CatBoost" in name:
        new_params["thread_count"] = n_jobs
    elif "XGB" in name or "LGBM" in name or "n_jobs" in new_params:
        new_params["n_jobs"] = n_jobs

    return new_params

def apply_seed_setting(params, model_class, random_state):
    """Pass the config seed to the model, unless one is already set.

    CatBoost calls the parameter `random_seed`; the others use `random_state`.
    Returns a new dict and never modifies the one passed in.
    """
    if random_state is None:
        return params

    params = dict(params)
    seed_name = "random_seed" if model_class.__name__.startswith("CatBoost") else "random_state"
    params.setdefault(seed_name, random_state)
    return params

def early_stopping_setup(model_kind, X_val, y_val, enabled=True, rounds=50):
    """Work out what a boosted model needs in order to use early stopping.

    Returns (extra_params, fit_kwargs): the first goes into the model's
    constructor, the second into model.fit(). When disabled, or for model
    kinds that don't support it, both are empty, so the model trains its
    full number of trees and the scoring fold is never used to stop it.
    """
    if not enabled:
        return {}, {}

    if model_kind == "xgboost":
        return (
            {"early_stopping_rounds": rounds},
            {"eval_set": [(X_val, y_val)], "verbose": False},
        )

    if model_kind == "lightgbm":
        import lightgbm

        return (
            {},
            {
                "eval_set": [(X_val, y_val)],
                "callbacks": [
                    lightgbm.early_stopping(rounds, verbose=False),
                    lightgbm.log_evaluation(period=-1),
                ],
            },
        )

    if model_kind == "catboost":
        return (
            {},
            {"eval_set": (X_val, y_val), "early_stopping_rounds": rounds},
        )

    return {}, {}
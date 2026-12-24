"""
Tests for src/models/training/trainer.py
"""

import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import FeatureEngineeringPipeline
from src.models.training.model_registry import MODEL_REGISTRY
from src.models.training.trainer import ModelTrainer


PIPELINE_CONFIG = {
    "scaler": "standard",
    "hashing_dim": 8,
    "feature_selection": {
        "variance_threshold": 0.0,
        "correlation_threshold": None,
        "protected_features": [],
    },
}


@pytest.fixture
def imbalanced_data():
    """300 rows, two numeric features, roughly 15% positives."""
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (X["a"] + rng.normal(size=n) > 1.5).astype(int).to_numpy()
    return X, y


def _fit_trainer(X, y, **trainer_kwargs):
    registry = {"logistic_regression": MODEL_REGISTRY["logistic_regression"]}
    trainer = ModelTrainer(model_registry=registry, **trainer_kwargs)
    trainer.fit(X, y, FeatureEngineeringPipeline(config=PIPELINE_CONFIG), cv=3)
    return trainer.leaderboard_


def test_leaderboard_default_primary_metric_is_roc_auc(imbalanced_data):
    X, y = imbalanced_data
    leaderboard = _fit_trainer(X, y)
    assert (leaderboard["primary_metric_name"] == "roc_auc").all()


def test_leaderboard_uses_primary_metric_override(imbalanced_data):
    X, y = imbalanced_data
    leaderboard = _fit_trainer(X, y, primary_metric="pr_auc")
    assert (leaderboard["primary_metric_name"] == "pr_auc").all()
    assert "pr_auc" in leaderboard.columns


def test_leaderboard_sorts_lower_is_better_metric_ascending(imbalanced_data):
    X, y = imbalanced_data
    registry = {
        name: MODEL_REGISTRY[name]
        for name in ["logistic_regression", "random_forest_classifier"]
    }
    trainer = ModelTrainer(model_registry=registry, primary_metric="log_loss")
    trainer.fit(X, y, FeatureEngineeringPipeline(config=PIPELINE_CONFIG), cv=3)
    values = trainer.leaderboard_["primary_metric_value"].tolist()
    assert values == sorted(values)  # smallest log loss (best) first


def test_leaderboard_sorts_higher_is_better_metric_descending_for_regression():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    y = (3 * X["a"] - X["b"] + rng.normal(size=120)).to_numpy()
    registry = {
        name: MODEL_REGISTRY[name]
        for name in ["ridge_regression", "lasso_regression"]
    }
    trainer = ModelTrainer(model_registry=registry, primary_metric="r2")
    trainer.fit(X, y, FeatureEngineeringPipeline(config=PIPELINE_CONFIG), cv=3)
    values = trainer.leaderboard_["primary_metric_value"].tolist()
    assert values == sorted(values, reverse=True)  # highest R² (best) first
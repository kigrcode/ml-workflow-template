import pytest

from src.models.training.validation import validate_param_overrides
from src.models.training.model_registry import MODEL_REGISTRY


def test_xgboost_accepts_scale_pos_weight():
    xgboost = pytest.importorskip("xgboost")
    validate_param_overrides(xgboost.XGBClassifier, {"scale_pos_weight": 10})


def test_xgboost_rejects_misspelt_parameter():
    xgboost = pytest.importorskip("xgboost")
    with pytest.raises(ValueError):
        validate_param_overrides(xgboost.XGBClassifier, {"scale_pos_wieght": 10})


def test_logistic_regression_accepts_class_weight():
    model_class = MODEL_REGISTRY["logistic_regression"]["model"]
    validate_param_overrides(model_class, {"class_weight": "balanced"})


def test_logistic_regression_rejects_unknown_parameter():
    model_class = MODEL_REGISTRY["logistic_regression"]["model"]
    with pytest.raises(ValueError):
        validate_param_overrides(model_class, {"class_wieght": "balanced"})
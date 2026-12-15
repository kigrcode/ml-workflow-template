from sklearn.ensemble import RandomForestClassifier

from src.models.training.model_registry import apply_seed_setting


class CatBoostClassifier:
    """Stand-in: the helper picks the CatBoost parameter name by class name."""


def test_sets_random_state_for_sklearn_model():
    out = apply_seed_setting({"n_estimators": 10}, RandomForestClassifier, 7)
    assert out["random_state"] == 7


def test_uses_random_seed_for_catboost():
    out = apply_seed_setting({}, CatBoostClassifier, 7)
    assert out["random_seed"] == 7
    assert "random_state" not in out


def test_none_seed_returns_params_unchanged():
    params = {"n_estimators": 10}
    assert apply_seed_setting(params, RandomForestClassifier, None) == params


def test_does_not_override_explicit_seed():
    out = apply_seed_setting({"random_state": 1}, RandomForestClassifier, 7)
    assert out["random_state"] == 1


def test_does_not_modify_input_dict():
    params = {"n_estimators": 10}
    apply_seed_setting(params, RandomForestClassifier, 7)
    assert params == {"n_estimators": 10}
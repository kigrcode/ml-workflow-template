from src.models.training.model_registry import early_stopping_setup

X_VAL, Y_VAL = [[1], [2]], [0, 1]


def test_disabled_returns_nothing_for_every_model_kind():
    for kind in ["catboost", "xgboost", "lightgbm", "other"]:
        assert early_stopping_setup(kind, X_VAL, Y_VAL, enabled=False) == ({}, {})


def test_unsupported_model_gets_nothing_even_when_enabled():
    assert early_stopping_setup("other", X_VAL, Y_VAL, enabled=True) == ({}, {})


def test_xgboost_gets_rounds_in_params_and_eval_set_in_fit():
    params, fit_kwargs = early_stopping_setup("xgboost", X_VAL, Y_VAL)
    assert params == {"early_stopping_rounds": 50}
    assert "eval_set" in fit_kwargs


def test_catboost_gets_rounds_in_fit():
    params, fit_kwargs = early_stopping_setup("catboost", X_VAL, Y_VAL)
    assert params == {}
    assert fit_kwargs["early_stopping_rounds"] == 50
    assert "eval_set" in fit_kwargs


def test_lightgbm_gets_callback_in_fit():
    params, fit_kwargs = early_stopping_setup("lightgbm", X_VAL, Y_VAL)
    assert params == {}
    assert "eval_set" in fit_kwargs
    assert len(fit_kwargs["callbacks"]) == 2
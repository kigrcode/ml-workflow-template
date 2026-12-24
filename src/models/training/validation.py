import inspect


def validate_param_overrides(model_class, overrides: dict) -> None:
    """
    Strict, minimal validation:
    - every override key must exist in model_class.__init__ signature or in get_params()
    - raise ValueError immediately on any invalid key
    """
    if not overrides:
        return

    valid_params = set(inspect.signature(model_class.__init__).parameters)
    # Some libraries (e.g. recent XGBoost) take most parameters via **kwargs,
    # so also accept anything the model reports through get_params().
    try:
        valid_params |= set(model_class().get_params())
    except Exception:
        pass

    for key in overrides:
        if key not in valid_params:
            raise ValueError(
                f"Invalid parameter '{key}' for {model_class.__name__}. "
                f"Allowed parameters include: {sorted(valid_params)}"
            )
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.features.feature_selector import run_feature_selection


def test_default_config_keeps_every_feature():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        rng.normal(size=(120, 6)), columns=[f"f{i}" for i in range(6)]
    )
    y = pd.Series((X["f0"] + rng.normal(size=120) > 0).astype(int))
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)

    selected, _ = run_feature_selection(
        X, y, model, task="classification", config={}
    )

    assert len(selected) == 6
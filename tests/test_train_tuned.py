from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge

from src.models.training.train_tuned import train_optuna


def test_optuna_maximizes_neg_scorers():
    # sklearn scorers are always higher-is-better, including neg_* ones
    X, y = make_regression(n_samples=60, n_features=5, noise=10, random_state=0)

    def space(trial):
        return {"alpha": trial.suggest_float("alpha", 0.01, 10.0)}

    study = train_optuna(
        Ridge, space, X, y,
        cv=3, n_trials=3,
        scoring="neg_mean_squared_error",
        random_state=0,
    )
    assert study.direction.name == "MAXIMIZE"
import pandas as pd

from src.features.build_features import add_domain_features


def _df():
    return pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})


def test_returns_dataframe_with_same_rows():
    out = add_domain_features(_df())
    assert isinstance(out, pd.DataFrame)
    assert len(out) == len(_df())


def test_does_not_modify_input_frame():
    df = _df()
    before = df.copy()
    add_domain_features(df)
    pd.testing.assert_frame_equal(df, before)
import pandas as pd
import pytest

from ship_power.audit import errors


def test_signed_error():
    y = pd.Series([2, 4])
    assert errors(y, pd.Series([1, 7])) == pytest.approx([5**0.5, 2, 1])


@pytest.mark.parametrize("p", [pd.Series([1, 2], index=[1, 0]), pd.Series([1, float("nan")])])
def test_bad_prediction(p):
    with pytest.raises((AssertionError, ValueError)):
        errors(pd.Series([1, 2]), p)

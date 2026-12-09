from grid_stability.report import num, pm, tt


def test_decimal_comma_and_minus():
    assert num(0.12345) == "0{,}123"
    assert num(-0.5, 2) == r"\ensuremath{-}0{,}50"
    assert num(None) == "---"


def test_mean_std():
    assert pm([1.0, 1.0]) == "1{,}00 $\\pm$ 0{,}00"


def test_underscore_escaped():
    assert tt("min_samples") == r"\texttt{min\_samples}"

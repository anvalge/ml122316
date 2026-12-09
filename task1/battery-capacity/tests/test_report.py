from battery_capacity.report import num, sci, tt


def test_decimal_comma_and_minus():
    assert num(0.12345) == "0{,}1235"
    assert num(-0.5, 2) == r"\ensuremath{-}0{,}50"


def test_alpha_format():
    assert sci(1e-6) == "$10^{-6}$"
    assert sci(5.6e-5) == r"$5{,}6\cdot 10^{-5}$"


def test_underscore_escaped():
    assert tt("poly_ols") == r"\texttt{poly\_ols}"

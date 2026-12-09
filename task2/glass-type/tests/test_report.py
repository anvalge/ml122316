from glass_type.report import num, pval, tt


def test_decimal_comma_and_minus():
    assert num(0.12345) == "0{,}123"
    assert num(-0.5, 2) == r"\ensuremath{-}0{,}50"


def test_underscore_escaped():
    assert tt("max_depth") == r"\texttt{max\_depth}"


def test_param_values():
    assert pval(None) == "None"
    assert pval(0.05172) == "0{,}0517"

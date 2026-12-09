from seismic_hazard.report import num, tt


def test_decimal_comma_and_minus():
    assert num(0.12345) == "0{,}123"
    assert num(-0.5, 2) == r"\ensuremath{-}0{,}50"


def test_underscore_escaped():
    assert tt("weight_decay") == r"\texttt{weight\_decay}"

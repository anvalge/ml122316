from ship_power.reference import ci, num


def test_decimal_comma():
    assert num(2.594, 2) == "2{,}59"
    assert num(-0.5, 1).startswith(r"\ensuremath{-}")
    assert ci(2.0, 3.1) == "[2{,}00; 3{,}10]"

from kovasznay_pinn.report import num, pm, sci


def test_decimal_comma_and_minus():
    assert num(0.12345) == "0{,}123"
    assert num(-0.5, 1) == r"\ensuremath{-}0{,}5"


def test_small_numbers_in_scientific_form():
    assert sci(8.5e-16) == r"\ensuremath{8{,}5\cdot 10^{-16}}"
    assert sci(0.25) == "0{,}25"


def test_mean_pm_std():
    assert pm({"mean": 0.1, "std": 0.02}) == r"0{,}100 \ensuremath{\pm} 0{,}020"

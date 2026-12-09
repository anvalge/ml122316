import pytest

from seismic_hazard.data import CATEGORICAL, COLUMNS, FEATURES, TARGET, parse_arff

HEADER = "@relation seismic-bumps\n" + "".join(f"@attribute {c} x\n" for c in COLUMNS) + "@data\n"
ROWS = "a,a,N,15180,48,-72,-72,a,0,0,0,0,0,0,0,0,0,0,0\nb,a,W,26960,540,101,112,a,2,1,1,0,0,0,0,0,3000,2000,1\n"


def test_parse_arff_columns_and_target():
    df = parse_arff(HEADER + "% комментарий\n" + ROWS)
    assert list(df.columns) == [*COLUMNS[:-1], TARGET]
    assert set(FEATURES) | {TARGET} == set(df.columns)
    assert df[TARGET].tolist() == [0, 1]
    assert df.loc[1, "energy"] == 3000.0
    assert df.loc[0, "shift"] == "N"


def test_wrong_header_rejected():
    with pytest.raises(ValueError):
        parse_arff(HEADER.replace("@attribute energy", "@attribute energy2") + ROWS)


def test_categorical_are_strings():
    df = parse_arff(HEADER + ROWS)
    for c in CATEGORICAL:
        assert df[c].dtype == object or str(df[c].dtype).startswith("str")

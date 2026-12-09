import io

import pandas as pd
import pytest

from glass_type.data import CLASSES, FEATURES, TARGET, parse

ROW = "1.52101,13.64,4.49,1.10,71.78,0.06,8.75,0.00,0.00,1"


def test_id_column_removed():
    uci = pd.read_csv(io.StringIO("1," + ROW), header=None)  # исходный glass.data с Id
    df = parse(uci)
    assert list(df.columns) == [*FEATURES, TARGET]
    assert df.loc[0, "RI"] == pytest.approx(1.52101)
    assert df.loc[0, TARGET] == 1


def test_copy_without_id_has_same_columns():
    df = parse(pd.read_csv(io.StringIO(ROW), header=None))
    assert list(df.columns) == [*FEATURES, TARGET]


def test_wrong_width_rejected():
    with pytest.raises(ValueError):
        parse(pd.read_csv(io.StringIO("1,2,3"), header=None))


def test_six_classes_without_class_4():
    assert 4 not in CLASSES and len(CLASSES) == 6

"""Базовые модели и предобработка без зависимости от PyTorch."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from seismic_hazard.data import CATEGORICAL, CATEGORIES, ENERGY, NUMERIC


def log_energy(x):
    """Энергетический класс: log10(1 + E), E в Дж."""
    return np.log10(1.0 + np.clip(x, 0.0, None))


def make_preprocessor(log_energy_input=False):
    """One-hot для оценок опасности и типа смены, стандартизация числовых величин.

    При log_energy_input=True энергии (genergy, energy, maxenergy) сначала переводятся в
    энергетический класс log10(1 + E) --- физический признак на входе.
    """
    energy_steps = [("scale", StandardScaler())]
    if log_energy_input:
        energy_steps.insert(0, ("log10", FunctionTransformer(log_energy)))
    other = [c for c in NUMERIC if c not in ENERGY]
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORIES[c] for c in CATEGORICAL],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL,
            ),
            ("energy", Pipeline(energy_steps), ENERGY),
            ("num", StandardScaler(), other),
        ]
    )


def make_baseline(name, seed):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 11),
            cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            scoring="average_precision",
            l1_ratios=(0,),
            max_iter=5000,
            use_legacy_attributes=False,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=500,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=20,
            random_state=seed,
        )
    raise ValueError(name)


# ------------------------------------------------------------------ разбиения и метрики
def split_fit_val(y, val_size, seed):
    """Стратифицированное деление обучающей части на fit и проверочную (val)."""
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=val_size, stratify=y, random_state=seed)


def rule_fpr(seismic, y):
    """Доля ложных тревог действующей оценки: тревога при seismic != 'a'."""
    alarm = np.asarray(seismic) != "a"
    y = np.asarray(y)
    return float(alarm[y == 0].mean()), float(alarm[y == 1].mean())


def threshold_for_fpr(scores_val, y_val, fpr):
    """Порог, при котором доля ложных тревог на проверочной части не больше fpr."""
    neg = np.sort(np.asarray(scores_val)[np.asarray(y_val) == 0])
    k = int(np.floor(fpr * len(neg)))  # допустимое число ложных тревог
    return float(neg[len(neg) - k - 1]) if k < len(neg) else float(neg[0] - 1e-12)

"""Модели, пространства поиска, разбиения и метрики многоклассовой классификации.

Масштабирование для линейного классификатора, kNN и SVM входит в Pipeline и заново
настраивается на каждом фолде. Деревья, лес и бустинг работают с исходными величинами.
"""

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_ORDER = ["dummy", "logreg", "knn", "svm", "tree", "forest", "boosting"]
SCALED = {"logreg", "knn", "svm"}
CLASS_WEIGHTS = [None, "balanced"]


def make_model(name, seed=0, forest_trees=300):
    """Pipeline модели; гиперпараметры задаются через set_params('clf__...')."""
    clf = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=5000),
        "knn": KNeighborsClassifier(),
        "svm": SVC(kernel="rbf"),
        "tree": DecisionTreeClassifier(random_state=seed),
        "forest": RandomForestClassifier(n_estimators=forest_trees, random_state=seed, n_jobs=-1),
        "boosting": HistGradientBoostingClassifier(early_stopping=False, random_state=seed),
    }[name]
    steps = [("scale", StandardScaler())] if name in SCALED else []
    return Pipeline([*steps, ("clf", clf)])


def search_space(name):
    """Сетки для GridSearchCV; для бустинга — распределения для RandomizedSearchCV."""
    if name == "logreg":
        return {"clf__C": list(np.logspace(-2, 3, 11)), "clf__class_weight": CLASS_WEIGHTS}
    if name == "knn":
        return {
            "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
            "clf__weights": ["uniform", "distance"],
        }
    if name == "svm":
        return {
            "clf__C": list(np.logspace(-1, 3, 9)),
            "clf__gamma": list(np.logspace(-3, 1, 9)),
            "clf__class_weight": CLASS_WEIGHTS,
        }
    if name == "tree":
        return {
            "clf__max_depth": [None, 3, 4, 5, 6, 8, 10],
            "clf__min_samples_leaf": [1, 2, 4, 8],
            "clf__class_weight": CLASS_WEIGHTS,
        }
    if name == "forest":
        return {
            "clf__max_features": ["sqrt", 0.5, 1.0],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__class_weight": CLASS_WEIGHTS,
        }
    if name == "boosting":
        return {
            "clf__learning_rate": loguniform(0.01, 0.5),
            "clf__max_iter": randint(50, 401),
            "clf__max_leaf_nodes": randint(4, 33),
            "clf__min_samples_leaf": randint(2, 21),
            "clf__l2_regularization": loguniform(1e-4, 10),
            "clf__class_weight": CLASS_WEIGHTS,
        }
    return {}


def split(df, features, target, test_size, seed):
    """Стратифицированное отложенное разбиение; возвращает индексы обучения и теста."""
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, stratify=df[target], random_state=seed)
    return np.sort(tr), np.sort(te)


def cv(folds, repeats, seed):
    return RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)


def scores(model, X):
    """Непрерывные оценки классов: predict_proba, иначе decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return model.decision_function(X)


def auc_ovr_per_class(y, s, classes):
    """ROC-AUC «класс против остальных» для каждого класса, присутствующего в y."""
    out = {}
    for j, c in enumerate(classes):
        pos = np.asarray(y) == c
        if 0 < pos.sum() < len(pos):
            out[int(c)] = float(roc_auc_score(pos, s[:, j]))
    return out


def auc_ovr_macro(y, s, classes):
    return float(np.mean(list(auc_ovr_per_class(y, s, classes).values())))


def auc_scorer(model, X, y):
    """Скорер для cross_validate: макроусреднённый ROC-AUC one-vs-rest."""
    return auc_ovr_macro(y, scores(model, X), model.classes_)


CV_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
    "roc_auc_ovr": auc_scorer,
}


def metrics(y, pred, s, classes):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "f1_weighted": float(f1_score(y, pred, average="weighted")),
        "roc_auc_ovr": auc_ovr_macro(y, s, classes),
    }


FPR_GRID = np.linspace(0.0, 1.0, 201)


def macro_roc(y, s, classes):
    """Макроусреднённая ROC-кривая OvR: среднее TPR классов на общей сетке FPR."""
    tprs = []
    for j, c in enumerate(classes):
        pos = np.asarray(y) == c
        if 0 < pos.sum() < len(pos):
            fpr, tpr, _ = roc_curve(pos, s[:, j])
            tprs.append(np.interp(FPR_GRID, fpr, tpr))
    tpr = np.mean(tprs, axis=0)
    tpr[0] = 0.0
    return FPR_GRID, tpr

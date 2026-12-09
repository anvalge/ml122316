"""Модели и метрики: PCA, FactorAnalysis, кластеризация и её показатели.

Масштабирование признаков задаётся явно: "center" --- только вычитание среднего
(единицы исходные, с, с^-2, с^-1), "standard" --- вычитание среднего и деление на
стандартное отклонение обучающей части (безразмерные величины).
"""

import numpy as np
from scipy.stats import norm
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SCALINGS = ["center", "standard"]


def split(n, test_size, seed):
    """Номера обучающих и контрольных расчётов (метки в разбиении не используются)."""
    return train_test_split(np.arange(n), test_size=test_size, random_state=seed)


def scaler(kind):
    if kind not in SCALINGS:
        raise ValueError(kind)
    return StandardScaler(with_std=kind == "standard")


def relative_error(Z, Zhat, mean):
    """Доля дисперсии, не восстановленная проекцией: ||Z - Zhat||^2 / ||Z - mean||^2."""
    return float(np.sum((Z - Zhat) ** 2) / np.sum((Z - mean) ** 2))


def reconstruction_errors(Ztr, Zte, dims, seed):
    """Ошибка восстановления PCA.inverse_transform на обучении и на отложенных данных."""
    out = {"dims": list(dims), "train": [], "test": []}
    for r in dims:
        p = PCA(n_components=r, random_state=seed).fit(Ztr)
        out["train"].append(relative_error(Ztr, p.inverse_transform(p.transform(Ztr)), p.mean_))
        out["test"].append(relative_error(Zte, p.inverse_transform(p.transform(Zte)), p.mean_))
    return out


def bootstrap_spectrum(Z, n, seed):
    """Доли объяснённой дисперсии и |cos| между PC1 выборки и PC1 бутстреп-повтора."""
    rng = np.random.default_rng(seed)
    ref = PCA().fit(Z).components_[0]
    ratios, cos1 = [], []
    for _ in range(n):
        p = PCA().fit(Z[rng.integers(0, len(Z), len(Z))])
        ratios.append(p.explained_variance_ratio_)
        cos1.append(abs(float(p.components_[0] @ ref)))
    return np.array(ratios), np.array(cos1)


def permutation_spectrum(Z, n, seed):
    """Спектр после независимой перестановки каждого столбца (связей между признаками нет)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        Zp = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])
        out.append(PCA().fit(Zp).explained_variance_ratio_)
    return np.array(out)


def diagonal_gaussian_loglik(Ztr, Zte):
    """Средний логарифм правдоподобия независимой гауссовой модели (0 факторов)."""
    mu, sd = Ztr.mean(axis=0), Ztr.std(axis=0)
    return float(norm.logpdf(Ztr, mu, sd).sum(axis=1).mean()), float(
        norm.logpdf(Zte, mu, sd).sum(axis=1).mean()
    )


def factor_analysis(Ztr, Zte, n_factors, seed):
    fa = FactorAnalysis(n_components=n_factors, random_state=seed).fit(Ztr)
    return fa, float(fa.score(Ztr)), float(fa.score(Zte))


def ppca_scores(Ztr, Zte, r, seed):
    """Вероятностный PCA той же размерности: правдоподобие сравнимо с FA."""
    p = PCA(n_components=r, random_state=seed).fit(Ztr)
    return float(p.score(Ztr)), float(p.score(Zte))


def kmeans(k, seed, n_init):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed)


def agglomerative(k):
    return AgglomerativeClustering(n_clusters=k, linkage="ward")


def cluster_metrics(X, labels):
    """Число групп, размеры, доля шума; силуэт и индекс Дэвиса--Болдина только на точках
    без шума и только если групп не меньше двух."""
    labels = np.asarray(labels)
    mask = labels != -1
    ids = sorted(set(labels[mask].tolist()))
    sizes = [int((labels == c).sum()) for c in ids]
    out = {
        "n_clusters": len(ids),
        "sizes": sizes,
        "noise_fraction": float(1 - mask.mean()),
        "silhouette": None,
        "davies_bouldin": None,
    }
    if len(ids) >= 2 and min(sizes) >= 2 and mask.sum() > len(ids):
        out["silhouette"] = float(silhouette_score(X[mask], labels[mask]))
        out["davies_bouldin"] = float(davies_bouldin_score(X[mask], labels[mask]))
    return out


def stability(X, make, ref, fraction, n_runs, seed):
    """ARI между решением на всей подвыборке и решениями на случайных её долях."""
    rng = np.random.default_rng(seed)
    m = round(fraction * len(X))
    out = []
    for i in range(n_runs):
        idx = np.sort(rng.choice(len(X), m, replace=False))
        out.append(float(adjusted_rand_score(ref[idx], make(i).fit_predict(X[idx]))))
    return out


def k_distance(X, min_samples):
    """Расстояние до (min_samples - 1)-го соседа, считая саму точку первой (как в DBSCAN
    scikit-learn: основная точка имеет не меньше min_samples точек в eps-окрестности)."""
    d, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(d[:, -1])[::-1]


def knee(y):
    """Номер точки излома убывающей кривой: наибольшее расстояние до хорды."""
    y = np.asarray(y, dtype=float)
    x = np.linspace(0, 1, len(y))
    yn = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax(np.abs(yn - (1 - x))))


def dbscan(eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples)

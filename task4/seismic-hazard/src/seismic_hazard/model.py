"""Предобработка, сеть на PyTorch с явным циклом обучения, базовые модели и метрики.

Предобработка (кодирование категорий и стандартизация) обучается только на обучающей части
внутри конвейера. Сеть обучается мини-батчами: прямой проход, функция потерь,
loss.backward(), optimizer.step(), optimizer.zero_grad(); ранняя остановка по проверочной
функции потерь с patience и возвратом лучших весов реализована в цикле.
"""

import copy
import time
from itertools import pairwise

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn

from seismic_hazard.data import CATEGORICAL, CATEGORIES, ENERGY, NUMERIC

ACTIVATIONS = {"identity": nn.Identity, "relu": nn.ReLU, "tanh": nn.Tanh}


# ------------------------------------------------------------------ предобработка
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


# ------------------------------------------------------------------ сеть
def make_net(n_in, hidden, activation="relu", dropout=0.0, n_out=1):
    """Полносвязная сеть: [Linear -> активация (-> Dropout)] * L -> Linear (логит)."""
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), ACTIVATIONS[activation]()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, n_out))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            # He для ReLU, Glorot для tanh и тождественной активации
            if activation == "relu":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


def n_params(net):
    """Число обучаемых параметров."""
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def n_params_formula(n_in, hidden, n_out=1):
    sizes = [n_in, *hidden, n_out]
    return int(sum((a + 1) * b for a, b in pairwise(sizes)))


def make_optimizer(name, params, lr, weight_decay=0.0, momentum=0.9):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


def _linear_layers(net):
    return [m for m in net if isinstance(m, nn.Linear)]


def train_net(X_fit, y_fit, X_val, y_val, hp, seed, task="binary", loss_override=None):
    """Явный цикл обучения с ранней остановкой.

    hp: hidden, activation, optimizer, lr, momentum, batch_size (0 --- весь набор),
    weight_decay, dropout, max_epochs, patience (None --- без остановки, все эпохи).
    Возвращает сеть с лучшими по проверке весами, последние веса и историю по эпохам:
    функции потерь обучения и проверки (в режиме eval, одинаковые единицы), средняя по шагам
    норма градиента и норма весов каждого слоя.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xf = torch.as_tensor(np.asarray(X_fit), dtype=torch.float32)
    yf = torch.as_tensor(np.asarray(y_fit), dtype=torch.float32).reshape(-1, 1)
    Xv = torch.as_tensor(np.asarray(X_val), dtype=torch.float32)
    yv = torch.as_tensor(np.asarray(y_val), dtype=torch.float32).reshape(-1, 1)
    net = make_net(Xf.shape[1], hp["hidden"], hp["activation"], hp.get("dropout", 0.0))
    loss_fn = nn.BCEWithLogitsLoss() if task == "binary" else nn.MSELoss()
    if loss_override is not None:
        loss_fn = loss_override
    opt = make_optimizer(
        hp["optimizer"], net.parameters(), hp["lr"], hp["weight_decay"], hp.get("momentum", 0.9)
    )
    lin = _linear_layers(net)
    n = len(Xf)
    bs = hp["batch_size"] or n
    patience = hp.get("patience")
    hist = {k: [] for k in ("train_loss", "val_loss", "grad_norm", "weight_norm", "grad_total")}
    best = (np.inf, 0, copy.deepcopy(net.state_dict()))
    diverged = False
    t0 = time.perf_counter()
    for epoch in range(1, hp["max_epochs"] + 1):
        net.train()
        perm = torch.randperm(n, generator=gen)
        gsum, gtot, steps = np.zeros(len(lin)), 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            loss = loss_fn(net(Xf[idx]), yf[idx])  # прямой проход и функция потерь
            loss.backward()  # обратный проход
            gsum += [m.weight.grad.norm().item() for m in lin]
            gtot += float(torch.sqrt(sum((p.grad**2).sum() for p in net.parameters())))
            steps += 1
            opt.step()
            opt.zero_grad()
        net.eval()
        with torch.no_grad():
            tr = loss_fn(net(Xf), yf).item()
            va = loss_fn(net(Xv), yv).item()
        hist["train_loss"].append(tr)
        hist["val_loss"].append(va)
        hist["grad_norm"].append((gsum / steps).tolist())
        hist["grad_total"].append(gtot / steps)
        hist["weight_norm"].append([m.weight.norm().item() for m in lin])
        if not (np.isfinite(tr) and np.isfinite(va)):
            diverged = True
            break
        if va < best[0] - 1e-6:
            best = (va, epoch, copy.deepcopy(net.state_dict()))
        elif patience is not None and epoch - best[1] >= patience:
            break
    seconds = time.perf_counter() - t0
    last_state = copy.deepcopy(net.state_dict())
    net.load_state_dict(best[2])
    net.eval()
    return {
        "net": net,
        "last_state": last_state,
        "history": hist,
        "best_epoch": best[1],
        "stop_epoch": len(hist["train_loss"]),
        "best_val_loss": float(best[0]),
        "seconds": seconds,
        "diverged": diverged,
        "n_params": n_params(net),
    }


def predict_net(net, X, state=None):
    if state is not None:
        net = copy.deepcopy(net)
        net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        out = net(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy().ravel()
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


# ------------------------------------------------------------------ базовые модели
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


def binary_metrics(y, score, thr):
    y = np.asarray(y)
    pred = (np.asarray(score) > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "alarms": int(tp + fp),
        "missed": int(fn),
        "false_alarms": int(fp),
    }


def fit_predict(kind, spec, X_tr, y_tr, X_ev, y_ev, split_seed, init_seed, val_size, keep=False):
    """Одна модель на одном разбиении.

    Обучающая часть (X_tr) делится на fit и val; предобработка и модель обучаются на fit,
    по val выполняется ранняя остановка сети и выбирается порог тревоги с той же долей
    ложных тревог, что у действующей оценки опасности seismic на обучающей части.
    Возвращает метрики на X_ev, оценки и (для сети) историю обучения.
    """
    y_tr, y_ev = np.asarray(y_tr), np.asarray(y_ev)
    i_fit, i_val = split_fit_val(y_tr, val_size, split_seed)
    pre = make_preprocessor(spec.get("log_energy", False))
    Xf = pre.fit_transform(X_tr.iloc[i_fit])
    Xv = pre.transform(X_tr.iloc[i_val])
    Xe = pre.transform(X_ev)
    out = {}
    if kind == "net":
        res = train_net(Xf, y_tr[i_fit], Xv, y_tr[i_val], spec, init_seed)
        s_val = sigmoid(predict_net(res["net"], Xv))
        out["val_score"] = s_val.tolist()
        s_ev = sigmoid(predict_net(res["net"], Xe))
        out.update(
            history=res["history"],
            best_epoch=res["best_epoch"],
            stop_epoch=res["stop_epoch"],
            seconds=res["seconds"],
            n_params=res["n_params"],
            diverged=res["diverged"],
            train_loss_best=res["history"]["train_loss"][res["best_epoch"] - 1]
            if res["best_epoch"]
            else float("nan"),
            val_loss_best=res["best_val_loss"],
        )
        if keep:
            s_last = sigmoid(predict_net(res["net"], Xe, res["last_state"]))
            out["ev_score_last"] = s_last.tolist()
    else:
        t0 = time.perf_counter()
        model = make_baseline(spec["name"], init_seed).fit(Xf, y_tr[i_fit])
        out["seconds"] = time.perf_counter() - t0
        s_val = model.predict_proba(Xv)[:, 1]
        s_ev = model.predict_proba(Xe)[:, 1]
        if spec["name"] == "logreg":
            out["C"] = float(np.ravel(model.C_)[0])
        if spec["name"] == "hgb":
            out["n_iter"] = int(model.n_iter_)
    budget, _ = rule_fpr(X_tr["seismic"], y_tr)
    thr = threshold_for_fpr(s_val, y_tr[i_val], budget)
    out.update(
        threshold=thr,
        fpr_budget=budget,
        metrics=binary_metrics(y_ev, s_ev, thr),
        val_metrics=binary_metrics(y_tr[i_val], s_val, thr),
        ev_score=s_ev.tolist(),
    )
    return out

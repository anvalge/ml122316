"""Сеть PINN, невязки уравнений Навье—Стокса, функция потерь и метрики.

Стационарные несжимаемые уравнения Навье—Стокса, nu = 1/Re:
    r_x = u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0,
    r_y = u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0,
    r_c = u_x + v_y = 0.
Производные считаются через torch.autograd по входам (x, y).
"""

import numpy as np
import torch
from torch import nn


class PINN(nn.Module):
    """Полносвязная сеть (x, y) -> (u, v, p) с tanh; вход линейно приводится к [-1, 1]."""

    def __init__(self, hidden, box):
        super().__init__()
        x0, x1, y0, y1 = box
        self.register_buffer("lo", torch.tensor([x0, y0], dtype=torch.float64))
        self.register_buffer("hi", torch.tensor([x1, y1], dtype=torch.float64))
        layers, width = [], 2
        for h in hidden:
            layers += [nn.Linear(width, h), nn.Tanh()]
            width = h
        layers.append(nn.Linear(width, 3))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xy):
        z = 2 * (xy - self.lo) / (self.hi - self.lo) - 1
        return self.net(z)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def grad(f, xy):
    return torch.autograd.grad(f, xy, torch.ones_like(f), create_graph=True)[0]


def residuals(fields, xy, re):
    """Невязки (r_x, r_y, r_c) для полей u, v, p, заданных как функции от xy."""
    u, v, p = fields[:, 0:1], fields[:, 1:2], fields[:, 2:3]
    nu = 1.0 / re
    gu, gv, gp = grad(u, xy), grad(v, xy), grad(p, xy)
    u_x, u_y, v_x, v_y = gu[:, 0:1], gu[:, 1:2], gv[:, 0:1], gv[:, 1:2]
    u_xx, u_yy = grad(u_x, xy)[:, 0:1], grad(u_y, xy)[:, 1:2]
    v_xx, v_yy = grad(v_x, xy)[:, 0:1], grad(v_y, xy)[:, 1:2]
    r_x = u * u_x + v * u_y + gp[:, 0:1] - nu * (u_xx + u_yy)
    r_y = u * v_x + v * v_y + gp[:, 1:2] - nu * (v_xx + v_yy)
    r_c = u_x + v_y
    return r_x, r_y, r_c


def loss_terms(model, interior, boundary, uv_boundary, re):
    """Средние квадраты: импульс, несжимаемость, граничное условие для u, v."""
    terms = {}
    if interior is not None and len(interior):
        xy = interior.clone().requires_grad_(True)
        r_x, r_y, r_c = residuals(model(xy), xy, re)
        terms["mom"] = (r_x**2 + r_y**2).mean()
        terms["div"] = (r_c**2).mean()
    out = model(boundary)[:, :2]
    terms["bc"] = ((out - uv_boundary) ** 2).sum(dim=1).mean()
    return terms


def total_loss(terms, w):
    """L = w_mom L_mom + w_div L_div + w_bc L_bc; отсутствующие слагаемые не входят."""
    return sum(w[k] * terms[k] for k in terms if w.get(k, 0.0) > 0)


def predict(model, xy, re):
    """Поля и невязки на точках xy (numpy, n x 2)."""
    t = torch.tensor(xy, dtype=torch.float64, requires_grad=True)
    f = model(t)
    r_x, r_y, r_c = residuals(f, t, re)
    return {
        "u": f[:, 0].detach().numpy(),
        "v": f[:, 1].detach().numpy(),
        "p": f[:, 2].detach().numpy(),
        "r_x": r_x[:, 0].detach().numpy(),
        "r_y": r_y[:, 0].detach().numpy(),
        "div": r_c[:, 0].detach().numpy(),
    }


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a) ** 2)))


def on_boundary(xy, box, tol=1e-12):
    x0, x1, y0, y1 = box
    x, y = xy[:, 0], xy[:, 1]
    return (
        (np.abs(x - x0) < tol)
        | (np.abs(x - x1) < tol)
        | (np.abs(y - y0) < tol)
        | (np.abs(y - y1) < tol)
    )


def field_metrics(pred, true, xy, box):
    """Статистические и физические метрики на тестовой сетке.

    Давление определено с точностью до константы, поэтому сравнивается после вычитания
    среднего по сетке у прогноза и у точного решения.
    """
    u, v, p = true[:, 0], true[:, 1], true[:, 2]
    pp = pred["p"] - pred["p"].mean()
    pt = p - p.mean()
    speed_err = np.hypot(pred["u"] - u, pred["v"] - v)
    b = on_boundary(xy, box)
    return {
        "rel_l2_u": rel_l2(pred["u"], u),
        "rel_l2_v": rel_l2(pred["v"], v),
        "rel_l2_p": rel_l2(pp, pt),
        "rmse_vel": rms(speed_err),
        "max_vel_err": float(speed_err.max()),
        "rmse_p": rms(pp - pt),
        "div_rms": rms(pred["div"]),
        "div_max": float(np.abs(pred["div"]).max()),
        "mom_rms": rms(np.hypot(pred["r_x"], pred["r_y"])),
        "bc_rms": rms(speed_err[b]),
    }

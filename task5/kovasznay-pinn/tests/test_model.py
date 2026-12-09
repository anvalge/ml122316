import numpy as np
import torch

from kovasznay_pinn import data
from kovasznay_pinn import model as M

BOX = (-0.5, 1.0, -0.5, 1.0)


def test_exact_solution_satisfies_navier_stokes():
    torch.set_default_dtype(torch.float64)
    xy = torch.tensor(data.grid(10, BOX), requires_grad=True)
    u, v, p = data.exact(xy[:, 0:1], xy[:, 1:2], 20.0, xp=torch)
    r_x, r_y, r_c = M.residuals(torch.cat([u, v, p], dim=1), xy, 20.0)
    for r in (r_x, r_y, r_c):
        assert r.abs().max().item() < 1e-10


def test_network_shapes_and_param_count():
    torch.set_default_dtype(torch.float64)
    net = M.PINN([32, 32, 32], BOX)
    assert M.n_params(net) == 2 * 32 + 32 + 2 * (32 * 32 + 32) + 32 * 3 + 3
    out = net(torch.zeros(5, 2))
    assert out.shape == (5, 3)


def test_loss_without_div_term():
    terms = {"mom": torch.tensor(1.0), "div": torch.tensor(5.0), "bc": torch.tensor(2.0)}
    assert M.total_loss(terms, {"mom": 1.0, "div": 0.0, "bc": 1.0}).item() == 3.0
    assert M.total_loss(terms, {"mom": 1.0, "div": 1.0, "bc": 1.0}).item() == 8.0


def test_pressure_compared_up_to_constant():
    xy = data.grid(6, BOX)
    u, v, p = data.exact(xy[:, 0], xy[:, 1], 20.0)
    pred = {"u": u, "v": v, "p": p + 3.0, "r_x": 0 * u, "r_y": 0 * u, "div": 0 * u}
    m = M.field_metrics(pred, np.column_stack([u, v, p]), xy, BOX)
    assert m["rel_l2_p"] < 1e-12
    assert m["rel_l2_u"] == 0.0

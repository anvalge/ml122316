import numpy as np
import pytest

from seismic_hazard.decision import cutoff, logit


def test_threshold():
    y = np.array([0, 1, 1, 0, 0, 1])
    s = np.array([0.1, 0.1, 0.3, 0.5, 0.5, 0.7])
    for r in [1, 5, 10, 20, 50]:
        h = cutoff(s, y, r)

        def cost(t, r=r):
            return sum(s[y == 0] >= t) + r * sum(s[y == 1] < t)

        assert cost(h) == min(cost(t) for t in [*s, np.inf])
    assert np.isfinite(logit(np.array([0.0, 1.0]))).all()


def test_torch_loss():
    torch = pytest.importorskip("torch")
    from seismic_hazard.limits import loss_grad
    from seismic_hazard.torch_limits import focal

    z = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    loss = focal(z, y)
    loss.backward()
    expected, g = loss_grad(z.detach().numpy(), y.numpy(), "focal", 1.0)
    assert loss.item() == pytest.approx(expected)
    np.testing.assert_allclose(z.grad.numpy(), g)

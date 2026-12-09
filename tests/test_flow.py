"""★ FULLY IMPLEMENTED guard-rail tests for flow.py. Must all pass."""
import torch

from zca_rae.flow import sample_t, training_loss, shift_t, euler_sample

torch.manual_seed(0)


class OptimalLinearModel(torch.nn.Module):
    """For y ~ N(0, I) data the optimal velocity is E[eps - y | x_t] which is
    linear in x_t: v*(x,t) = (2t - 1) / (t^2 + (1-t)^2) * x. Using it, the
    Euler sampler must produce ~N(0, I) samples."""

    def forward(self, x, t, labels):
        t_ = t.view(-1, 1, 1)
        coef = (2 * t_ - 1) / (t_**2 + (1 - t_) ** 2)
        return coef * x


def test_sample_t_ranges():
    for kind in ("uniform", "lognorm"):
        t = sample_t(10000, "cpu", kind)
        assert t.min() > 0 and t.max() < 1


def test_shift_identity_and_monotone():
    t = torch.linspace(0, 1, 11)
    assert torch.allclose(shift_t(t, 1.0), t)
    s = shift_t(t, 3.0)
    assert (s[1:] > s[:-1]).all()
    assert abs(s[0].item()) < 1e-8 and abs(s[-1].item() - 1.0) < 1e-8


def test_training_loss_zero_for_perfect_model():
    """A model returning exactly (eps - y) has zero loss; verify by seeding the
    generator identically so the loss's internal draws are reproducible."""
    y = torch.randn(8, 16, 32)
    labels = torch.zeros(8, dtype=torch.long)

    class Cheat(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.captured = None
        def forward(self, x, t, lab):
            return self.captured

    # reconstruct eps from x_t: eps = (x_t - (1-t) y) / t  -- instead, easier:
    # run loss twice with same generator; second time feed back the true target.
    g = torch.Generator().manual_seed(42)
    t = sample_t(8, "cpu", "uniform", g)
    eps = torch.randn(y.shape, generator=g)
    cheat = Cheat()
    cheat.captured = eps - y
    g2 = torch.Generator().manual_seed(42)
    loss = training_loss(cheat, y, labels, "uniform", g2)
    assert loss.item() < 1e-10


def test_training_loss_finite_and_positive_for_random_model():
    model = torch.nn.Sequential()  # identity on x_t

    class Wrap(torch.nn.Module):
        def forward(self, x, t, labels):
            return x

    loss = training_loss(Wrap(), torch.randn(4, 16, 32), torch.zeros(4, dtype=torch.long))
    assert torch.isfinite(loss) and loss.item() > 0


def test_euler_sampler_recovers_standard_normal():
    """With the closed-form optimal velocity for N(0,I) data, samples must be
    ~N(0,I): mean ~0, var ~1 (tolerances loose for 50-step Euler bias)."""
    model = OptimalLinearModel()
    g = torch.Generator().manual_seed(7)
    y0 = euler_sample(model, (2048, 4, 8), torch.zeros(2048, dtype=torch.long),
                      steps=100, device="cpu", generator=g)
    flat = y0.reshape(-1)
    assert abs(flat.mean().item()) < 0.05
    assert abs(flat.var().item() - 1.0) < 0.15


def test_cfg_equals_uncond_when_scale_one():
    """cfg_scale=1.0 must take the single-forward path (no null-label calls)."""
    calls = []

    class Spy(OptimalLinearModel):
        def forward(self, x, t, labels):
            calls.append(labels.clone())
            return super().forward(x, t, labels)

    labels = torch.arange(4)
    euler_sample(Spy(), (4, 2, 8), labels, steps=5, cfg_scale=1.0, device="cpu",
                 generator=torch.Generator().manual_seed(0))
    assert len(calls) == 5
    assert all((c == labels).all() for c in calls)

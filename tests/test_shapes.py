"""Shape-contract tests for the modules the executor implements. SKELETON:
un-skip each test as its module lands. These define the interfaces — if a test
here needs changing, the implementation (not the test) is probably wrong;
escalate in BUILD_REPORT.md rather than editing silently.
"""
import pytest
import torch

D_RAE, D_VAE, N = 768, 16, 256


def test_dit_shapes_and_null_label():
    from zca_rae.dit import DiT
    for d in (D_RAE, D_VAE):
        m = DiT(in_dim=d)
        x = torch.randn(2, N, d)
        t = torch.rand(2)
        y = torch.tensor([3, 1000])  # includes CFG null id
        out = m(x, t, y)
        assert out.shape == (2, N, d)
        assert torch.isfinite(out).all()


def test_dit_final_layer_zero_init():
    from zca_rae.dit import DiT
    m = DiT(in_dim=D_RAE)
    out = m(torch.randn(2, N, D_RAE), torch.rand(2), torch.zeros(2, dtype=torch.long))
    assert out.abs().max().item() == 0.0  # adaLN-Zero => exactly zero at init


def test_encoder_contracts():
    from zca_rae.encoder import build_coder
    img = torch.rand(2, 3, 256, 256) * 2 - 1
    dino = build_coder("dinov2")
    tok = dino.encode(img.cuda())
    assert tok.shape == (2, N, D_RAE)
    vae = build_coder("sdvae")
    tok = vae.encode(img.cuda())
    assert tok.shape == (2, N, D_VAE)
    rec = vae.decode(tok)
    assert rec.shape == (2, 3, 256, 256)


def test_dataset_contracts():
    from zca_rae.data import ImageNet256
    ds = ImageNet256("val", hflip=False)
    img, label = ds[0]
    assert img.shape == (3, 256, 256) and img.dtype == torch.float32
    assert -1.0 <= img.min() and img.max() <= 1.0
    assert 0 <= label < 1000


def test_ema_swap_roundtrip():
    from zca_rae.ema import EMA
    m = torch.nn.Linear(4, 4)
    orig = m.weight.detach().clone()
    ema = EMA(m, decay=0.5)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    with ema.swap(m):
        assert not torch.allclose(m.weight, orig + 1.0)  # shadow loaded
    assert torch.allclose(m.weight, orig + 1.0)  # restored

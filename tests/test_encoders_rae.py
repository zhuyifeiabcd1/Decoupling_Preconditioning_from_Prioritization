"""CPU contracts for the E5 second-encoder coders (fake diffusers RAE; no download)."""
import sys
import types

import pytest
import torch
from torch import nn

from zca_rae import decoder as dec_mod
from zca_rae import encoder as enc_mod
from zca_rae import utils


class FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(768, 16 * 16 * 3)

    def forward(self, tokens, return_dict=True):
        return types.SimpleNamespace(logits=self.lin(tokens))

    def unpatchify(self, logits):
        b = logits.shape[0]
        return torch.sigmoid(logits).view(b, 16, 16, 16, 16, 3).permute(0, 5, 1, 3, 2, 4).reshape(b, 3, 256, 256)


class FakeRAE(nn.Module):
    calls = []

    def __init__(self, source, encoder_type):
        super().__init__()
        self.source = source
        self.config = types.SimpleNamespace(encoder_type=encoder_type, encoder_input_size=256,
                                            encoder_patch_size=16)
        self.encoder = nn.Linear(3, 768)
        self.decoder = FakeDecoder()
        mean, std = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) if encoder_type == "siglip2" else (
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        self.register_buffer("m", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(std).view(1, 3, 1, 1))

    @classmethod
    def from_pretrained(cls, source, low_cpu_mem_usage=True, output_loading_info=False):
        kind = "siglip2" if "siglip2" in str(source) else "mae" if "mae" in str(source) else "dinov2"
        model = cls(source, kind)
        return (model, {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}) if output_loading_info else model

    def _resize_and_normalize(self, x):
        FakeRAE.calls.append(("norm", float(x.min()), float(x.max())))
        return (x - self.m) / self.s

    def _encoder_forward_fn(self, encoder, x, *extra):
        FakeRAE.calls.append(("fwd", extra))
        pooled = x.unfold(2, 16, 16).unfold(3, 16, 16).mean((-1, -2))      # (B, 3, 16, 16)
        return encoder(pooled.flatten(2).transpose(1, 2))                  # (B, 256, 768)

    def _denormalize_image(self, x):
        return x * self.s + self.m


@pytest.fixture
def fake_diffusers(monkeypatch, tmp_path):
    mod = types.ModuleType("diffusers")
    mod.AutoencoderRAE = FakeRAE
    monkeypatch.setitem(sys.modules, "diffusers", mod)
    monkeypatch.setattr(utils, "DATA_ROOT", tmp_path)
    FakeRAE.calls.clear()
    return tmp_path


@pytest.mark.parametrize("kind", ["mae", "siglip2"])
def test_second_coder_contract(fake_diffusers, kind):
    coder = enc_mod.build_coder(kind, device="cpu")
    assert isinstance(coder, enc_mod.SecondRAECoder)
    assert not hasattr(coder.rae, "decoder")
    img = torch.rand(2, 3, 256, 256) * 2 - 1
    tok = coder.encode(img)
    assert tok.shape == (2, 256, 768) and tok.dtype == torch.float32
    norm, fwd = FakeRAE.calls
    assert norm[1] >= 0.0 and norm[2] <= 1.0           # [-1,1] mapped to [0,1] before RAE normalization
    assert fwd[1] == ((16,) if kind == "mae" else ())  # MAE forward gets the patch size, SigLIP2 does not


def test_source_prefers_local_install(fake_diffusers):
    assert enc_mod.rae_source("mae") == enc_mod.RAE_REPOS["mae"]
    local = fake_diffusers / "decoder" / "mae"
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")
    assert enc_mod.rae_source("mae") == str(local)
    assert enc_mod.rae_source("dinov2") == str(fake_diffusers / "decoder" / "official")
    with pytest.raises(ValueError):
        enc_mod.rae_source("sdvae")


def test_wrong_checkpoint_kind_rejected(fake_diffusers, monkeypatch):
    monkeypatch.setitem(enc_mod.RAE_REPOS, "mae", "some/siglip2-repo")
    with pytest.raises(ValueError, match="encoder_type"):
        enc_mod.SecondRAECoder("mae", device="cpu")


def test_rae_decoder_for_second_kind(fake_diffusers):
    d = dec_mod.load_rae_decoder("siglip2", device="cpu")
    assert isinstance(d, dec_mod.OfficialRAEDecoder)
    img = d(torch.randn(2, 256, 768))
    assert img.shape == (2, 3, 256, 256) and float(img.min()) >= -1 and float(img.max()) <= 1


def test_dinov2_path_untouched():
    assert "dinov2" not in enc_mod.RAE_REPOS
    assert enc_mod.DINOv2Coder is not enc_mod.SecondRAECoder

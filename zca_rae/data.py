"""ImageNet-256 on-disk dataset. SKELETON — fill TODO(impl) per CODE_PLAN §4/s01.

Disk layout (written by scripts/s01_prepare_data.py):
    DATA_ROOT/imagenet256/{train,val}/<wnid>/<name>.jpg   # already 256x256 center-cropped

Contract:
- __getitem__ -> (img, label): img float32 tensor (3, 256, 256) in [-1, 1],
  label int64 in [0, 999]. Train applies ONLY random horizontal flip
  (deterministic under the worker seed; both arms share seed => bit-identical
  streams, CODE_PLAN §0.2). No random crop.
- Class index = sorted(wnid) order; persist mapping to imagenet256/class_map.json
  the first time and always reload it afterwards (never re-derive silently).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision.transforms import functional as TF

from .utils import DATA_ROOT


class ImageNet256(Dataset):
    def __init__(self, split: str = "train", hflip: bool = True):
        self.root = DATA_ROOT / "imagenet256" / split
        self.hflip = hflip and split == "train"
        if split not in {"train", "val"}:
            raise ValueError(f"split must be train or val, got {split}")
        if not self.root.exists():
            raise FileNotFoundError(
                f"missing prepared ImageNet256 split: {self.root}. Run scripts/s01_prepare_data.py first."
            )

        map_path = DATA_ROOT / "imagenet256" / "class_map.json"
        if map_path.exists():
            class_map = json.loads(map_path.read_text())
        else:
            train_root = DATA_ROOT / "imagenet256" / "train"
            source_root = train_root if train_root.exists() else self.root
            wnids = sorted(p.name for p in source_root.iterdir() if p.is_dir())
            if len(wnids) != 1000:
                raise RuntimeError(
                    f"cannot build class_map.json: expected 1000 class dirs under {source_root}, found {len(wnids)}"
                )
            class_map = {wnid: i for i, wnid in enumerate(wnids)}
            map_path.write_text(json.dumps(class_map, indent=2, sort_keys=True))

        self.class_map = class_map
        samples = []
        for wnid, label in sorted(class_map.items(), key=lambda kv: kv[1]):
            class_dir = self.root / wnid
            if not class_dir.exists():
                continue
            files = sorted(
                p for p in class_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            samples.extend((p, int(label)) for p in files)
        if not samples:
            raise RuntimeError(f"no images found under {self.root}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            x = TF.to_tensor(img).mul_(2.0).sub_(1.0)
        if self.hflip and torch.rand(()) < 0.5:
            x = torch.flip(x, dims=(2,))
        return x, label


class CachedSDVAETokens(Dataset):
    """Pre-encoded SDVAE tokens written by scripts/s08_cache_sdvae.py.

    __getitem__ -> (tokens float32 (256, 16), label int). hflip mirrors the
    pixel-space pipeline: one torch.rand(()) draw per sample selects the
    flipped-orientation cache (same RNG-consumption pattern as ImageNet256).
    """

    def __init__(self, cache_dir, hflip: bool = True):
        import json as _json

        import numpy as np

        self.dir = Path(cache_dir)
        meta = _json.loads((self.dir / "meta.json").read_text())
        if not meta.get("done"):
            raise RuntimeError(
                f"sdvae cache incomplete (cursor={meta.get('cursor')}); run scripts/s08_cache_sdvae.py"
            )
        n, nt, td = meta["n"], meta["num_tokens"], meta["token_dim"]
        self.tokens = np.memmap(self.dir / "tokens.f16", dtype=np.float16, mode="r", shape=(n, nt, td))
        self.tokens_flip = np.memmap(self.dir / "tokens_flip.f16", dtype=np.float16, mode="r", shape=(n, nt, td))
        self.labels = np.memmap(self.dir / "labels.i64", dtype=np.int64, mode="r", shape=(n,))
        self.hflip = hflip
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        src = self.tokens
        if self.hflip and torch.rand(()) < 0.5:
            src = self.tokens_flip
        t = torch.from_numpy(np.array(src[idx])).float()
        return t, int(self.labels[idx])


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_train_loader(batch_size: int, seed: int = 0, num_workers: int = 8) -> DataLoader:
    """Infinite-epoch loader: shuffle with torch.Generator(seed), drop_last=True,
    pin_memory, persistent_workers. Caller re-creates sampler each epoch with
    seed+epoch so resume can fast-forward deterministically (store epoch+step
    in the checkpoint). TODO(impl)."""
    ds = ImageNet256("train", hflip=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init,
        generator=g,
    )

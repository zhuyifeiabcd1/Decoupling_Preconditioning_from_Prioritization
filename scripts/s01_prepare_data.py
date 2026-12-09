#!/usr/bin/env python
"""R001: stream ImageNet-1k from HF, resize+center-crop to 256, write JPEGs."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from zca_rae.fid import build_ref_stats
from zca_rae.utils import DATA_ROOT

EXPECTED = {"train": 1_281_167, "val": 50_000}
HF_SPLITS = {"train": "train", "val": "validation"}
LOCAL_CANDIDATES = [
    Path(os.environ["IMAGENET1K_ROOT"]) if os.environ.get("IMAGENET1K_ROOT") else None,
]


def read_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text().strip()
    return None


def resize_center_crop(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if w < h:
        new_w, new_h = 256, round(h * 256 / w)
    else:
        new_h, new_w = 256, round(w * 256 / h)
    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - 256) // 2
    top = (new_h - 256) // 2
    return img.crop((left, top, left + 256, top + 256))


def get_label_key(ds) -> str:
    for key in ("label", "labels"):
        if key in ds.features:
            return key
    raise KeyError(f"could not find label key in dataset features: {ds.features}")


def build_class_map(ds, label_key: str) -> dict[str, int]:
    names = ds.features[label_key].names
    if len(names) != 1000:
        raise RuntimeError(f"expected 1000 ImageNet class names, got {len(names)}")
    return {name: i for i, name in enumerate(names)}


def count_images(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for p in root.rglob("*.jpg") if p.is_file())


def detect_local_root() -> Path | None:
    for root in LOCAL_CANDIDATES:
        if root is None:
            continue
        if (root / "train").is_dir() and ((root / "val").is_dir() or (root / "validation").is_dir()):
            return root
    return None


def source_split_dir(source_root: Path, split: str) -> Path:
    if split == "train":
        p = source_root / "train"
    else:
        p = source_root / "val"
        if not p.exists():
            p = source_root / "validation"
    if not p.exists():
        raise FileNotFoundError(f"missing local ImageNet {split} split under {source_root}")
    return p


def local_class_map(source_root: Path) -> dict[str, int]:
    train_root = source_split_dir(source_root, "train")
    wnids = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if len(wnids) != 1000:
        raise RuntimeError(f"expected 1000 train class dirs under {train_root}, found {len(wnids)}")
    return {wnid: i for i, wnid in enumerate(wnids)}


def local_paths(source_root: Path, split: str, class_map: dict[str, int]) -> list[tuple[Path, str]]:
    root = source_split_dir(source_root, split)
    paths = []
    for wnid in sorted(class_map, key=class_map.get):
        class_dir = root / wnid
        if not class_dir.exists():
            continue
        files = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        paths.extend((p, wnid) for p in files)
    if len(paths) != EXPECTED[split]:
        raise RuntimeError(f"{split}: expected {EXPECTED[split]} local images under {root}, found {len(paths)}")
    return paths


def prepare_local_split(source_root: Path, split: str, class_map: dict[str, int]) -> None:
    out_root = DATA_ROOT / "imagenet256" / split
    out_root.mkdir(parents=True, exist_ok=True)
    existing = count_images(out_root)
    if existing == EXPECTED[split]:
        print(f"{split}: already complete ({existing} images), skipping")
        return
    paths = local_paths(source_root, split, class_map)
    pbar = tqdm(paths, total=EXPECTED[split], desc=f"prepare local {split}")
    for idx, (src, wnid) in enumerate(pbar):
        dst_dir = out_root / wnid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{idx:08d}.jpg"
        if dst.exists():
            continue
        with Image.open(src) as img:
            img = resize_center_crop(img)
        img.save(dst, quality=96, subsampling=0)
        if idx % 1000 == 0:
            pbar.set_postfix(done=idx)

    final_count = count_images(out_root)
    if final_count != EXPECTED[split]:
        raise RuntimeError(f"{split}: expected {EXPECTED[split]} images, found {final_count}")
    n_classes = sum(1 for p in out_root.iterdir() if p.is_dir())
    if n_classes != 1000:
        raise RuntimeError(f"{split}: expected 1000 classes, found {n_classes}")


def prepare_hf_split(split: str, token: str) -> None:
    out_root = DATA_ROOT / "imagenet256" / split
    out_root.mkdir(parents=True, exist_ok=True)
    existing = count_images(out_root)
    if existing == EXPECTED[split]:
        print(f"{split}: already complete ({existing} images), skipping")
        return

    try:
        ds = load_dataset("ILSVRC/imagenet-1k", split=HF_SPLITS[split], streaming=True, token=token)
    except Exception as exc:
        raise RuntimeError(
            "failed to open HF gated ImageNet dataset. Ensure HF_TOKEN is set and access to "
            "ILSVRC/imagenet-1k has been accepted."
        ) from exc

    label_key = get_label_key(ds)
    class_map = build_class_map(ds, label_key)
    map_path = DATA_ROOT / "imagenet256" / "class_map.json"
    if not map_path.exists():
        map_path.write_text(json.dumps(class_map, indent=2, sort_keys=True))

    pbar = tqdm(ds, total=EXPECTED[split], desc=f"prepare {split}")
    written = existing
    for idx, ex in enumerate(pbar):
        label = int(ex[label_key])
        wnid = ds.features[label_key].int2str(label)
        dst_dir = out_root / wnid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{idx:08d}.jpg"
        if dst.exists():
            continue
        img = resize_center_crop(ex["image"])
        img.save(dst, quality=96, subsampling=0)
        written += 1
        if written % 1000 == 0:
            pbar.set_postfix(written=written)

    final_count = count_images(out_root)
    if final_count != EXPECTED[split]:
        raise RuntimeError(f"{split}: expected {EXPECTED[split]} images, found {final_count}")
    n_classes = sum(1 for p in out_root.iterdir() if p.is_dir())
    if n_classes != 1000:
        raise RuntimeError(f"{split}: expected 1000 classes, found {n_classes}")


def all_train_paths() -> list[Path]:
    root = DATA_ROOT / "imagenet256" / "train"
    paths = sorted(p for p in root.rglob("*.jpg") if p.is_file())
    if len(paths) != EXPECTED["train"]:
        raise RuntimeError(f"expected {EXPECTED['train']} train images, found {len(paths)}")
    return paths


def save_sanity_grid(paths: list[Path]) -> Path:
    rng = random.Random(0)
    picks = rng.sample(paths, 16)
    grid = Image.new("RGB", (4 * 256, 4 * 256))
    for i, p in enumerate(picks):
        with Image.open(p) as img:
            grid.paste(img.convert("RGB"), ((i % 4) * 256, (i // 4) * 256))
    out = DATA_ROOT / "stats" / "data_sanity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    return out


def save_ref_list(paths: list[Path]) -> Path:
    out = DATA_ROOT / "fid_ref" / "ref50k_list.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and len(out.read_text().splitlines()) == 50000:
        return out
    rng = random.Random(0)
    picks = rng.sample(paths, 50000)
    out.write_text("\n".join(str(p.resolve()) for p in picks) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=None, help="Local ImageNet root with train/val class dirs.")
    parser.add_argument("--skip-fid-stats", action="store_true")
    args = parser.parse_args()

    source_root = args.source_root or detect_local_root()
    if source_root is not None:
        class_map = local_class_map(source_root)
        map_path = DATA_ROOT / "imagenet256" / "class_map.json"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        if not map_path.exists():
            map_path.write_text(json.dumps(class_map, indent=2, sort_keys=True))
        print(f"using local ImageNet source: {source_root}")
        prepare_local_split(source_root, "train", class_map)
        prepare_local_split(source_root, "val", class_map)
    else:
        token = read_token()
        if not token:
            raise RuntimeError(
                "No local ImageNet source found, HF_TOKEN is not set, and ~/.cache/huggingface/token is missing. "
                "Pass --source-root /path/to/imagenet1k or provide a token with accepted ILSVRC/imagenet-1k access."
            )
        prepare_hf_split("train", token)
        prepare_hf_split("val", token)
    paths = all_train_paths()
    grid = save_sanity_grid(paths)
    ref_list = save_ref_list(paths)
    print(f"data_sanity={grid}")
    print(f"ref50k_list={ref_list}")
    if not args.skip_fid_stats:
        build_ref_stats(str(ref_list))


if __name__ == "__main__":
    main()

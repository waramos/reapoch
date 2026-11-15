"""Prepare BBBC038v1 (stage1_train) into one tensor file for training.

Usage:
    python prepare.py SOURCE_DIR OUTPUT_FILE [--size 256] [--download]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import stat
import urllib.request
import zipfile
from pathlib import Path, PureWindowsPath

import torch
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ARCHIVE_URL = "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip"
ARCHIVE_NAME = "stage1_train.zip"
SOURCE_NAME = "BBBC038v1 stage1_train"


def download_archive(url: str, dest: Path) -> tuple[int, str]:
    """Download `url` to `dest` and return `(size_bytes, sha256_hex)`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Unpack `archive_path` into `dest_dir`, refusing any member escaping `dest_dir`."""
    root = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        planned: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in zf.infolist():
            raw = info.filename
            if not raw or "\x00" in raw:
                raise ValueError(f"unsafe archive member name: {raw!r}")
            if raw.startswith(("/", "\\")) or PureWindowsPath(raw).is_absolute() or ":" in raw:
                raise ValueError(f"refusing absolute or drive path in archive: {raw!r}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"refusing symbolic link in archive: {raw!r}")
            parts = [part for part in raw.replace("\\", "/").split("/") if part and part != "."]
            if any(part == ".." for part in parts):
                raise ValueError(f"refusing parent traversal in archive: {raw!r}")
            target = root.joinpath(*parts).resolve()
            if target != root and not target.is_relative_to(root):
                raise ValueError(f"refusing member outside destination: {raw!r}")
            if not info.is_dir() and target == root:
                raise ValueError(f"refusing file overwriting destination root: {raw!r}")
            planned.append((info, target))

        for info, target in planned:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def _sample_dirs_in(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    found = [
        entry
        for entry in directory.iterdir()
        if entry.is_dir()
        and not entry.name.startswith(".")
        and entry.name != "__MACOSX"
        and (entry / "images").is_dir()
        and (entry / "masks").is_dir()
    ]
    return sorted(found, key=lambda p: p.name)


def find_sample_dirs(source_dir: Path) -> list[Path]:
    """Return sorted `<id>` sample directories from `SOURCE_DIR` or `SOURCE_DIR/stage1_train`."""
    for candidate in (source_dir / "stage1_train", source_dir):
        dirs = _sample_dirs_in(candidate)
        if dirs:
            return dirs
    raise FileNotFoundError(f"no <id>/images and <id>/masks directories found under {source_dir}")


def is_val_id(sample_id: str) -> bool:
    """True when the first 8 hex digits of sha256(id) mod 5 equal 0."""
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 5 == 0


def load_sample(sample_dir: Path, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read and resize one image and its unioned binary nucleus mask as `uint8` tensors."""
    sample_id = sample_dir.name
    image_path = sample_dir / "images" / f"{sample_id}.png"
    if not image_path.is_file():
        candidates = sorted((sample_dir / "images").glob("*.png"))
        if not candidates:
            raise FileNotFoundError(f"no PNG image found in {sample_dir / 'images'}")
        image_path = candidates[0]

    image = read_image(str(image_path), mode=ImageReadMode.RGB)
    mask_paths = sorted((sample_dir / "masks").glob("*.png"))
    if mask_paths:
        union: torch.Tensor | None = None
        for mask_path in mask_paths:
            mask = read_image(str(mask_path), mode=ImageReadMode.GRAY)
            if mask.shape[-2:] != image.shape[-2:]:
                raise ValueError(
                    f"mask {mask_path.name} shape {tuple(mask.shape)} "
                    f"does not match image {image_path.name} shape {tuple(image.shape)}"
                )
            union = mask if union is None else torch.maximum(union, mask)
        assert union is not None
        binary_mask = (union > 0).to(torch.uint8)
    else:
        binary_mask = torch.zeros((1, image.shape[1], image.shape[2]), dtype=torch.uint8)

    resized_image = TF.resize(
        image, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True
    ).to(torch.uint8)
    resized_mask = TF.resize(binary_mask, [size, size], interpolation=InterpolationMode.NEAREST).to(
        torch.uint8
    )
    return resized_image, resized_mask


def prepare(source_dir: Path, output_file: Path, size: int, download: bool) -> None:
    if size <= 0:
        raise ValueError(f"--size must be positive, got {size}")
    if download:
        archive_path = source_dir / ARCHIVE_NAME
        archive_size, archive_sha256 = download_archive(ARCHIVE_URL, archive_path)
        print(f"archive: {archive_path}  size={archive_size} bytes  sha256={archive_sha256}")
        safe_extract_zip(archive_path, source_dir)

    sample_dirs = find_sample_dirs(source_dir)
    train_images: list[torch.Tensor] = []
    train_masks: list[torch.Tensor] = []
    train_ids: list[str] = []
    val_images: list[torch.Tensor] = []
    val_masks: list[torch.Tensor] = []
    val_ids: list[str] = []

    for sample_dir in sample_dirs:
        sample_id = sample_dir.name
        image, mask = load_sample(sample_dir, size)
        if is_val_id(sample_id):
            val_images.append(image)
            val_masks.append(mask)
            val_ids.append(sample_id)
        else:
            train_images.append(image)
            train_masks.append(mask)
            train_ids.append(sample_id)

    empty_images = torch.empty((0, 3, size, size), dtype=torch.uint8)
    empty_masks = torch.empty((0, 1, size, size), dtype=torch.uint8)
    train_images_t = torch.stack(train_images) if train_images else empty_images.clone()
    train_masks_t = torch.stack(train_masks) if train_masks else empty_masks.clone()
    val_images_t = torch.stack(val_images) if val_images else empty_images.clone()
    val_masks_t = torch.stack(val_masks) if val_masks else empty_masks.clone()

    payload = {
        "train_images": train_images_t,
        "train_masks": train_masks_t,
        "val_images": val_images_t,
        "val_masks": val_masks_t,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "size": int(size),
        "source": SOURCE_NAME,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_file.with_name(f".{output_file.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
        os.replace(tmp, output_file)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    total_pixels = train_masks_t.numel() + val_masks_t.numel()
    nucleus_pixels = int(train_masks_t.sum().item() + val_masks_t.sum().item())
    fraction = nucleus_pixels / total_pixels if total_pixels > 0 else 0.0
    print(
        f"saved {output_file}: train={len(train_ids)}, val={len(val_ids)}, "
        f"nuclei_fraction={fraction:.4f}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare BBBC038v1 stage1_train tensor archive.")
    parser.add_argument("source_dir", type=Path, help="Directory holding stage1_train data.")
    parser.add_argument("output_file", type=Path, help="Output .pt tensor file.")
    parser.add_argument("--size", type=int, default=256, help="Output spatial size (default: 256).")
    parser.add_argument(
        "--download", action="store_true", help="Download and unpack stage1_train.zip first."
    )
    args = parser.parse_args(argv)
    prepare(args.source_dir, args.output_file, size=args.size, download=args.download)


if __name__ == "__main__":
    main()

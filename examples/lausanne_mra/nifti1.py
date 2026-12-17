"""A small reader and writer for single-file NIfTI-1 images (.nii and .nii.gz).

It needs only the standard library and numpy. It reads what a training script needs from a
scan: the voxels with their scaling applied, the voxel sizes in millimetres and the grid's
affine. It refuses what it does not understand (NIfTI-2, two-file images, complex or RGB
voxels, more than three dimensions) with a message that says what was found.
"""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HEADER_SIZE = 348
# A single-file image puts four bytes of extension flags after the header.
DATA_OFFSET = 352
# 896 x 896 x 668 voxels: room for the largest matrix the cohort's protocols list (896 in
# plane), and 2 GB as float32, about what a 12 GB machine can hold beside a resampled copy.
MAX_VOXELS = 2**29
# Header extensions sit between the flags and the image; this is far more than any uses.
MAX_EXTENSIONS = 1 << 24

DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
    1024: np.int64,
    1280: np.uint64,
}
CODES = {np.dtype(value): key for key, value in DTYPES.items()}
# xyzt_units & 7: the spatial unit, as a factor to millimetres. 0 is "unknown".
UNITS_TO_MM = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}


@dataclass
class NiftiImage:
    """The voxels of an image (scaling applied) and what its header says about the grid."""

    data: np.ndarray
    spacing: tuple[float, float, float]
    affine: np.ndarray
    header: dict[str, Any]


def _open(path: Path):
    return gzip.open(path, "rb") if path.name.endswith(".gz") else path.open("rb")


def _endian(raw: bytes, name: str) -> str:
    if struct.unpack("<i", raw[:4])[0] == HEADER_SIZE:
        return "<"
    if struct.unpack(">i", raw[:4])[0] == HEADER_SIZE:
        return ">"
    if struct.unpack("<i", raw[:4])[0] == 540 or struct.unpack(">i", raw[:4])[0] == 540:
        raise ValueError(f"{name}: a NIfTI-2 image, which this reader does not handle")
    raise ValueError(f"{name}: not a NIfTI-1 image (the first four bytes are not 348)")


def parse_header(raw: bytes, name: str = "image") -> dict[str, Any]:
    """Read the fields of a 348-byte NIfTI-1 header that a training script needs."""
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{name}: file ends after {len(raw)} bytes, inside the header")
    e = _endian(raw, name)
    magic = raw[344:348]
    if magic == b"ni1\x00":
        raise ValueError(f"{name}: a two-file (.hdr/.img) image, which this reader does not handle")
    if magic != b"n+1\x00":
        raise ValueError(f"{name}: magic {magic!r} is not that of a single-file NIfTI-1 image")
    dim = struct.unpack(e + "8h", raw[40:56])
    datatype, bitpix = struct.unpack(e + "2h", raw[70:74])
    pixdim = struct.unpack(e + "8f", raw[76:108])
    vox_offset, scl_slope, scl_inter = struct.unpack(e + "3f", raw[108:120])
    xyzt_units = raw[123]
    qform_code, sform_code = struct.unpack(e + "2h", raw[252:256])
    quatern = struct.unpack(e + "6f", raw[256:280])
    srow = np.array(struct.unpack(e + "12f", raw[280:328]), dtype=np.float64).reshape(3, 4)
    ndim = dim[0]
    if not 1 <= ndim <= 7:
        raise ValueError(f"{name}: dim[0] is {ndim}, outside 1 to 7")
    shape = tuple(int(n) for n in dim[1 : ndim + 1])
    if any(n < 1 for n in shape):
        raise ValueError(f"{name}: dimensions {shape} include one below 1")
    # A 3D scan is sometimes stored with trailing dimensions of one.
    if len(shape) > 3 and any(n != 1 for n in shape[3:]):
        raise ValueError(f"{name}: dimensions {shape}; only a 3D image is handled")
    shape = (shape + (1, 1, 1))[:3]
    if datatype not in DTYPES:
        raise ValueError(f"{name}: datatype code {datatype} is not a real-valued scalar type")
    if np.dtype(DTYPES[datatype]).itemsize * 8 != bitpix:
        raise ValueError(f"{name}: bitpix {bitpix} does not match datatype code {datatype}")
    unit = xyzt_units & 7
    if unit not in UNITS_TO_MM:
        raise ValueError(f"{name}: spatial unit code {unit} is not metre, mm or micron")
    spacing = tuple(abs(float(p)) * UNITS_TO_MM[unit] for p in pixdim[1:4])
    if not all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError(f"{name}: voxel sizes {spacing} are not positive")
    return {
        "endian": e,
        "shape": shape,
        "datatype": int(datatype),
        "pixdim": tuple(float(p) for p in pixdim),
        "spacing": spacing,
        "unit_code": int(unit),
        "vox_offset": float(vox_offset),
        "scl_slope": float(scl_slope),
        "scl_inter": float(scl_inter),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "quatern": tuple(float(q) for q in quatern),
        "srow": srow,
    }


def header_affine(header: dict[str, Any]) -> np.ndarray:
    """The voxel-to-world matrix: the sform if set, else the qform, else the voxel sizes."""
    scale = UNITS_TO_MM[header["unit_code"]]
    if header["sform_code"] > 0:
        affine = np.eye(4)
        affine[:3] = header["srow"]
        affine[:3] *= scale
        affine[3, 3] = 1.0
        return affine
    pixdim = header["pixdim"]
    if header["qform_code"] > 0:
        b, c, d, qx, qy, qz = header["quatern"]
        a = float(np.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d))))
        rotation = np.array(
            [
                [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
                [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b],
            ]
        )
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        affine = np.eye(4)
        affine[:3, :3] = rotation * np.array([pixdim[1], pixdim[2], qfac * pixdim[3]]) * scale
        affine[:3, 3] = np.array([qx, qy, qz]) * scale
        return affine
    return np.diag([*header["spacing"], 1.0])


def read_header(path: str | Path) -> dict[str, Any]:
    """Read only the header, which for a compressed file means decompressing 348 bytes."""
    path = Path(path)
    with _open(path) as handle:
        raw = handle.read(HEADER_SIZE)
    header = parse_header(raw, path.name)
    header["affine"] = header_affine(header)
    return header


def read_nifti(path: str | Path) -> NiftiImage:
    """Read an image. Scaling (scl_slope, scl_inter) is applied, giving float32 voxels in C order.

    The header is read first, and then only the bytes it says the image takes: a small
    compressed file can hold far more than that, which is never decompressed.
    """
    path = Path(path)
    with _open(path) as handle:
        head = handle.read(HEADER_SIZE)
        header = parse_header(head, path.name)
        dtype = np.dtype(DTYPES[header["datatype"]]).newbyteorder(header["endian"])
        count = math.prod(header["shape"])
        if count > MAX_VOXELS:
            raise ValueError(
                f"{path.name}: {header['shape']} is {count} voxels, more than the "
                f"{MAX_VOXELS} this reader will hold"
            )
        offset = int(header["vox_offset"])
        if offset < DATA_OFFSET:
            raise ValueError(f"{path.name}: vox_offset {offset} lies inside the header")
        if offset > MAX_EXTENSIONS + DATA_OFFSET:
            raise ValueError(f"{path.name}: vox_offset {offset} leaves too much before the image")
        end = offset + count * dtype.itemsize
        raw = head + handle.read(end - len(head))
    header["affine"] = header_affine(header)
    if len(raw) < end:
        raise ValueError(f"{path.name}: file holds {len(raw)} bytes, the image needs {end}")
    # NIfTI stores the first axis fastest, which is Fortran order. The voxels are put in C
    # order here, in one copy from the file's bytes: prepare.py's resampling, normalising and
    # patch cutting would otherwise make slower strided copies of the float32 volume.
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
    data = data.reshape(header["shape"], order="F").astype(np.float32, order="C")
    slope, inter = header["scl_slope"], header["scl_inter"]
    # A slope of zero (or not a number) means "no scaling", by the standard.
    if np.isfinite(slope) and slope != 0 and not (slope == 1 and inter == 0):
        # In place, so that a scaled file never needs a second volume.
        data *= np.float32(slope)
        data += np.float32(inter)
    return NiftiImage(data=data, spacing=header["spacing"], affine=header["affine"], header=header)


def write_nifti(
    path: str | Path,
    data: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    slope: float = 1.0,
    inter: float = 0.0,
    unit_code: int = 2,
    big_endian: bool = False,
) -> Path:
    """Write a 3D image as single-file NIfTI-1, compressed when the name ends in .gz.

    The voxels are written as they are, in their own type; `slope` and `inter` are put in the
    header, so a reader returns `data * slope + inter`. It exists for the tests.
    """
    path = Path(path)
    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError("write_nifti writes 3D images only")
    if data.dtype not in CODES:
        raise ValueError(f"no NIfTI datatype for {data.dtype}")
    e = ">" if big_endian else "<"
    header = bytearray(HEADER_SIZE)
    struct.pack_into(e + "i", header, 0, HEADER_SIZE)
    struct.pack_into(e + "8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    code = CODES[data.dtype]
    struct.pack_into(e + "2h", header, 70, code, data.dtype.itemsize * 8)
    struct.pack_into(e + "8f", header, 76, 1.0, *spacing, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into(e + "3f", header, 108, float(DATA_OFFSET), slope, inter)
    header[123] = unit_code
    struct.pack_into(e + "2h", header, 252, 0, 1)
    srow = np.zeros((3, 4))
    srow[0, 0], srow[1, 1], srow[2, 2] = spacing
    struct.pack_into(e + "12f", header, 280, *srow.ravel())
    header[344:348] = b"n+1\x00"
    body = data.astype(data.dtype.newbyteorder(e)).tobytes(order="F")
    payload = bytes(header) + b"\x00" * (DATA_OFFSET - HEADER_SIZE) + body
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wb") as handle:
        handle.write(payload)
    return path

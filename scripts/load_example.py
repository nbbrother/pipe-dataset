#!/usr/bin/env python3
"""Sanity check + minimal loader for the Pipe Dataset sample.

The point clouds are headerless ``numpy.ndarray.tofile()`` dumps: little-endian
float32, flat, interleaved ``x, y, z``. Shape is therefore inferred from the
file size as ``(len(raw) / 12, 3)``.

Verifies that:
  1. every ``.bin`` decodes to a finite ``(N, 3)`` float32 array,
  2. the number of clouds matches the shipped label arrays,
  3. label arrays are finite and 1-D.

Usage:
    python scripts/load_example.py
    python scripts/load_example.py --plot 1     # also scatter-plot pipe_1.bin
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT, "data", "points_bin")
DRAG_NPY = os.path.join(ROOT, "labels", "labels_drag.npy")
VELMAX_NPY = os.path.join(ROOT, "labels", "labels_velmax.npy")

BYTES_PER_POINT = 3 * 4  # 3 coordinates x float32


def index_of(path: str) -> int:
    """``pipe_<i>.bin`` -> i."""
    return int(os.path.basename(path).split("_")[1].split(".")[0])


def load_cloud(path: str) -> np.ndarray:
    """Decode a headerless float32 xyz dump into ``(N, 3)``."""
    raw = open(path, "rb").read()
    if len(raw) == 0 or len(raw) % BYTES_PER_POINT != 0:
        raise ValueError(f"{os.path.basename(path)}: size {len(raw)} is not a multiple of {BYTES_PER_POINT}")
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", type=int, default=None, help="case index i to scatter-plot pipe_<i>.bin")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(BIN_DIR, "*.bin")))
    if not files:
        print(f"no .bin files found under {BIN_DIR}")
        return 1

    sizes: list[int] = []
    bad: list[str] = []
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []

    for path in files:
        try:
            pts = load_cloud(path)
        except ValueError as exc:
            bad.append(str(exc))
            continue
        if not np.isfinite(pts).all():
            bad.append(f"{os.path.basename(path)}: non-finite values")
            continue
        sizes.append(pts.shape[0])
        mins.append(pts.min(axis=0))
        maxs.append(pts.max(axis=0))

    drag = np.load(DRAG_NPY)
    velmax = np.load(VELMAX_NPY)

    print(f"clouds loaded     : {len(sizes)}  ({len(files)} .bin files)")
    print(f"dtype / layout    : little-endian float32, (N, 3) interleaved xyz")
    print(f"points per case   : min {min(sizes)}  max {max(sizes)}  mean {np.mean(sizes):.1f}")
    print(f"total points      : {sum(sizes)}")
    print(f"coordinate range  : x {np.min(np.array(mins)[:, 0]):.3f} … {np.max(np.array(maxs)[:, 0]):.3f}")
    print(f"                    y {np.min(np.array(mins)[:, 1]):.3f} … {np.max(np.array(maxs)[:, 1]):.3f}")
    print(f"                    z {np.min(np.array(mins)[:, 2]):.3f} … {np.max(np.array(maxs)[:, 2]):.3f}")
    print(f"labels_drag.npy   : shape {drag.shape} dtype {drag.dtype} range {drag.min():.4f} … {drag.max():.4f}")
    print(f"labels_velmax.npy : shape {velmax.shape} dtype {velmax.dtype} range {velmax.min():.2f} … {velmax.max():.2f}")

    problems: list[str] = []
    if len(sizes) != drag.shape[0]:
        problems.append(f"cloud count {len(sizes)} != label count {drag.shape[0]}")
    if drag.shape != velmax.shape:
        problems.append(f"label shapes differ: {drag.shape} vs {velmax.shape}")
    if not (np.isfinite(drag).all() and np.isfinite(velmax).all()):
        problems.append("non-finite label values")

    if args.plot is not None:
        import matplotlib.pyplot as plt

        target = os.path.join(BIN_DIR, f"pipe_{args.plot}.bin")
        if not os.path.exists(target):
            print(f"pipe_{args.plot}.bin not found in this sample")
        else:
            pts = load_cloud(target)
            k = index_of(target)
            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.5, c=pts[:, 2], cmap="viridis")
            ax.set_title(f"pipe_{k}.bin — {pts.shape[0]} points | "
                         f"drag={float(drag[k]):.4f}, velmax={float(velmax[k]):.2f}")
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            plt.tight_layout()
            out = os.path.join(ROOT, f"pipe_{k}.png")
            plt.savefig(out, dpi=140)
            print(f"plot written to   : {out}")

    if bad:
        problems.append(f"{len(bad)} malformed files: {bad[:5]}")

    for p in problems:
        print("!!", p)
    print("RESULT            :", "OK" if not problems else "PROBLEMS FOUND")
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main())
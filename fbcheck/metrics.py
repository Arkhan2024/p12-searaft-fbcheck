"""Metrik dan akumulator EPE."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage

LARGE_MOTION_PX = 40.0   # gerak besar: |acuan| > 40 piksel per bingkai (kelompok s40+ Sintel)


def epe_map(flow: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """EPE per piksel: jarak Euclid antara ujung vektor prediksi dan vektor acuan."""
    return np.linalg.norm(flow - gt, axis=-1).astype(np.float32)


def motion_boundary_mask(gt: np.ndarray, jump_px: float = 1.0, dilate: int = 1) -> np.ndarray:
    """Batas gerak dari acuan (definisi tim, untuk analisis tambahan).

    Piksel dianggap batas bila selisih vektor acuan dengan salah satu tetangga
    4-arah melebihi `jump_px`, lalu diperlebar `dilate` piksel.
    """
    d = np.zeros(gt.shape[:2], dtype=bool)
    dx = np.linalg.norm(gt[:, 1:] - gt[:, :-1], axis=-1) > jump_px
    dy = np.linalg.norm(gt[1:, :] - gt[:-1, :], axis=-1) > jump_px
    d[:, 1:] |= dx
    d[:, :-1] |= dx
    d[1:, :] |= dy
    d[:-1, :] |= dy
    if dilate > 0:
        d = ndimage.binary_dilation(d, iterations=dilate)
    return d


def region_masks(gt: np.ndarray, valid: np.ndarray, occ: np.ndarray | None) -> dict:
    """Wilayah evaluasi. Semua wilayah hanya memuat piksel dengan acuan valid."""
    mag = np.linalg.norm(gt, axis=-1)
    regions = {
        "all": valid,
        "s40": valid & (mag > LARGE_MOTION_PX),
        "mb": valid & motion_boundary_mask(gt),
    }
    if occ is not None:
        regions["occ"] = valid & occ
        regions["noc"] = valid & ~occ
    return regions


class Accumulator:
    """Menjumlahkan EPE dan banyak piksel per (kunci, wilayah).

    EPE akhir = total EPE / total piksel (rata-rata berbobot piksel, seperti
    evaluasi Sintel), bukan rata-rata dari rata-rata per pasangan.
    """

    def __init__(self):
        self.sum = defaultdict(float)
        self.cnt = defaultdict(int)

    def add(self, key, epe: np.ndarray, regions: dict):
        for name, m in regions.items():
            n = int(m.sum())
            if n:
                self.sum[(key, name)] += float(epe[m].sum(dtype=np.float64))
                self.cnt[(key, name)] += n

    def add_scalar(self, key, name, value_sum: float, count: int):
        self.sum[(key, name)] += float(value_sum)
        self.cnt[(key, name)] += int(count)

    def mean(self, key, name):
        n = self.cnt.get((key, name), 0)
        return self.sum[(key, name)] / n if n else float("nan")

    def count(self, key, name):
        return self.cnt.get((key, name), 0)

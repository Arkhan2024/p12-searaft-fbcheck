"""Uji konsistensi maju-balik dan koreksi median.

Konvensi: medan gerak disimpan sebagai array float32 berbentuk (H, W, 2),
dengan komponen [..., 0] = gerak horizontal (u, arah x) dan
[..., 1] = gerak vertikal (v, arah y), dalam satuan piksel.

Modul ini hanya memakai NumPy/SciPy agar mudah diuji tanpa GPU.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Delapan tetangga dalam jendela 3x3 (piksel pusat tidak ikut).
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1)]


def bilinear_sample(field: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Membaca `field` (H, W, C) di koordinat pecahan (x, y) dengan interpolasi bilinear.

    Mengembalikan (nilai, valid). `valid` False bila koordinat berada di luar
    gambar (x < 0, x > W-1, y < 0, atau y > H-1).
    """
    H, W = field.shape[:2]
    valid = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc = np.clip(x, 0, W - 1)
    yc = np.clip(y, 0, H - 1)
    x0 = np.floor(xc).astype(np.int64)
    y0 = np.floor(yc).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (xc - x0)[..., None].astype(np.float32)
    wy = (yc - y0)[..., None].astype(np.float32)
    f00 = field[y0, x0]
    f01 = field[y0, x1]
    f10 = field[y1, x0]
    f11 = field[y1, x1]
    out = (1 - wy) * ((1 - wx) * f00 + wx * f01) + wy * ((1 - wx) * f10 + wx * f11)
    return out.astype(np.float32), valid


def round_trip_residual(fwd: np.ndarray, bwd: np.ndarray) -> np.ndarray:
    """Jarak pulang-pergi d(x) = || f(x) + b(x + f(x)) ||_2.

    `fwd` adalah gerak bingkai 1 -> 2, `bwd` gerak bingkai 2 -> 1.
    Gerak balik dibaca di x + f(x) dengan interpolasi bilinear.
    Piksel yang tujuannya keluar bingkai diberi NaN (pemeriksaan tidak valid).
    """
    H, W = fwd.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    xt = xs + fwd[..., 0]
    yt = ys + fwd[..., 1]
    b_at, valid = bilinear_sample(bwd, xt, yt)
    res = np.linalg.norm(fwd + b_at, axis=-1).astype(np.float32)
    res[~valid] = np.nan
    return res


def neighbor_stack(a: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Susun 8 tetangga 3x3 untuk setiap piksel.

    a: (H, W) atau (H, W, C). Hasil: (8, H, W) atau (8, H, W, C).
    Tetangga di luar gambar diisi `fill` (NaN), sehingga tidak pernah dihitung
    sebagai tetangga konsisten.
    """
    pad = [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2)
    ap = np.pad(a.astype(np.float32), pad, mode="constant", constant_values=fill)
    H, W = a.shape[:2]
    return np.stack([ap[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in NEIGHBOR_OFFSETS], axis=0)


def threshold_map(fwd: np.ndarray, tau: float, rel: float = 0.0) -> np.ndarray:
    """Ambang per piksel: tau + rel * |f(x)|.

    rel = 0 memberi ambang tunggal (rancangan utama paket). rel > 0 adalah
    varian eksplorasi "ambang yang mengikuti besar gerak".
    """
    if rel == 0.0:
        return np.full(fwd.shape[:2], tau, dtype=np.float32)
    mag = np.linalg.norm(fwd, axis=-1)
    return (tau + rel * mag).astype(np.float32)


class NeighborCache:
    """Menyimpan tumpukan tetangga agar banyak nilai ambang bisa diuji dengan murah."""

    def __init__(self, fwd: np.ndarray, residual: np.ndarray):
        self.fwd = fwd
        self.residual = residual
        self.nb_flow = neighbor_stack(fwd)          # (8, H, W, 2)
        self.nb_res = neighbor_stack(residual)      # (8, H, W)
        self.mag = np.linalg.norm(fwd, axis=-1).astype(np.float32)
        self.nb_mag = neighbor_stack(self.mag)      # (8, H, W)


def selective_median(fwd: np.ndarray, residual: np.ndarray, tau: float, rel: float = 0.0,
                     min_neighbors: int = 3, cache: NeighborCache | None = None):
    """Koreksi selektif sesuai paket P12 (langkah 4.3).

    Piksel x diperiksa bila d(x) > ambang(x). Tetangga y dalam jendela 3x3
    dianggap konsisten bila d(y) <= ambang(y) (dan pemeriksaannya valid).
    Jika ada sedikitnya `min_neighbors` tetangga konsisten, f(x) diganti median
    komponen horizontal dan median komponen vertikal tetangga tersebut.
    Selain itu prediksi awal dipertahankan. Piksel dengan pemeriksaan tidak
    valid (NaN, tujuan di luar bingkai) tidak diubah.

    Mengembalikan (flow_terkoreksi, info) dengan info berisi mask `flagged`,
    `corrected`, dan jumlah tetangga konsisten `n_consistent`.
    """
    if cache is None:
        cache = NeighborCache(fwd, residual)
    thr = threshold_map(fwd, tau, rel)
    flagged = np.isfinite(residual) & (residual > thr)
    if rel == 0.0:
        nb_thr = tau
    else:
        nb_thr = tau + rel * cache.nb_mag
    with np.errstate(invalid="ignore"):
        consistent = np.isfinite(cache.nb_res) & (cache.nb_res <= nb_thr)   # (8, H, W)
    n_ok = consistent.sum(axis=0)
    corrected = flagged & (n_ok >= min_neighbors)

    out = fwd.copy()
    if corrected.any():
        iy, ix = np.nonzero(corrected)
        vals = cache.nb_flow[:, iy, ix, :]                 # (8, N, 2)
        ok = consistent[:, iy, ix]                         # (8, N)
        vals = np.where(ok[..., None], vals, np.nan)
        out[iy, ix, :] = np.nanmedian(vals, axis=0)        # median per komponen
    info = {"flagged": flagged, "corrected": corrected, "n_consistent": n_ok}
    return out, info


def global_median(fwd: np.ndarray, size: int = 3) -> np.ndarray:
    """Pembanding sederhana: filter median 3x3 per komponen pada semua piksel.

    Tepi gambar memakai replikasi piksel terdekat (mode='nearest').
    """
    out = np.empty_like(fwd)
    for c in range(fwd.shape[-1]):
        out[..., c] = ndimage.median_filter(fwd[..., c], size=size, mode="nearest")
    return out

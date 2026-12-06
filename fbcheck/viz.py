"""Visualisasi aliran, residual, mask koreksi, dan peta galat."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _color_wheel():
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    ncols = RY + YG + GC + CB + BM + MR
    cw = np.zeros((ncols, 3))
    col = 0
    cw[0:RY, 0] = 255
    cw[0:RY, 1] = np.floor(255 * np.arange(RY) / RY)
    col += RY
    cw[col:col + YG, 0] = 255 - np.floor(255 * np.arange(YG) / YG)
    cw[col:col + YG, 1] = 255
    col += YG
    cw[col:col + GC, 1] = 255
    cw[col:col + GC, 2] = np.floor(255 * np.arange(GC) / GC)
    col += GC
    cw[col:col + CB, 1] = 255 - np.floor(255 * np.arange(CB) / CB)
    cw[col:col + CB, 2] = 255
    col += CB
    cw[col:col + BM, 2] = 255
    cw[col:col + BM, 0] = np.floor(255 * np.arange(BM) / BM)
    col += BM
    cw[col:col + MR, 2] = 255 - np.floor(255 * np.arange(MR) / MR)
    cw[col:col + MR, 0] = 255
    return cw


def flow_to_color(flow: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Pewarnaan aliran gaya Middlebury (arah = warna, besar = saturasi)."""
    u, v = flow[..., 0], flow[..., 1]
    mag = np.sqrt(u ** 2 + v ** 2)
    if max_mag is None:
        max_mag = max(np.percentile(mag, 99), 1e-6)
    u, v = u / max_mag, v / max_mag
    rad = np.sqrt(u ** 2 + v ** 2)
    a = np.arctan2(-v, -u) / np.pi
    cw = _color_wheel()
    ncols = cw.shape[0]
    fk = (a + 1) / 2 * (ncols - 1)
    k0 = np.floor(fk).astype(int)
    k1 = (k0 + 1) % ncols
    f = fk - k0
    img = np.zeros(flow.shape[:2] + (3,))
    for i in range(3):
        c0, c1 = cw[k0, i] / 255.0, cw[k1, i] / 255.0
        c = (1 - f) * c0 + f * c1
        inside = rad <= 1
        c[inside] = 1 - rad[inside] * (1 - c[inside])
        c[~inside] *= 0.75
        img[..., i] = c
    return (img * 255).clip(0, 255).astype(np.uint8)


def example_figure(path, img1, gt, flow_a, flow_c, residual, flagged, corrected,
                   epe_a, epe_c, valid, title: str, tau: float, res_clip: float | None = None):
    """Panel 2x4: bingkai, acuan, aliran asli, aliran terkoreksi, residual, mask, galat asli, selisih galat."""
    max_mag = max(np.percentile(np.linalg.norm(gt, axis=-1), 99), 1e-6)
    if res_clip is None:
        res_clip = max(3 * tau, 5.0)
    err_clip = max(np.percentile(epe_a[valid], 99) if valid.any() else 1.0, 1.0)

    mask_rgb = np.full(img1.shape, 235, np.uint8)
    mask_rgb[flagged & ~corrected] = (230, 120, 0)      # tertandai, tetangga konsisten < 3
    mask_rgb[corrected] = (200, 0, 0)                    # tertandai dan dikoreksi
    mask_rgb[~np.isfinite(residual)] = (120, 120, 120)  # pemeriksaan tidak valid

    d_epe = np.where(valid, epe_c - epe_a, np.nan)
    lim = max(np.nanpercentile(np.abs(d_epe[corrected]), 99) if corrected.any() else 1.0, 0.5)

    fig, ax = plt.subplots(2, 4, figsize=(18, 5.4))
    panels = [
        (img1, "(a) Bingkai 1", None),
        (flow_to_color(gt, max_mag), "(b) Aliran acuan", None),
        (flow_to_color(flow_a, max_mag), f"(c) SEA-RAFT asli  EPE={np.mean(epe_a[valid]):.3f}", None),
        (flow_to_color(flow_c, max_mag), f"(d) Median selektif  EPE={np.mean(epe_c[valid]):.3f}", None),
    ]
    for i, (im, t, _) in enumerate(panels):
        ax[0, i].imshow(im)
        ax[0, i].set_title(t, fontsize=10)
    r = np.where(np.isfinite(residual), residual, np.nan)
    cmap = plt.get_cmap("magma").with_extremes(bad=(0.5, 0.5, 0.5))
    h = ax[1, 0].imshow(np.clip(r, 0, res_clip), cmap=cmap, vmin=0, vmax=res_clip)
    ax[1, 0].set_title(f"(e) Residual pulang-pergi d(x) [px], τ={tau:g}", fontsize=10)
    fig.colorbar(h, ax=ax[1, 0], fraction=0.025)
    ax[1, 1].imshow(mask_rgb)
    ax[1, 1].set_title(f"(f) Mask: merah=dikoreksi ({corrected.mean() * 100:.2f}%), "
                       f"oranye=tetangga<3", fontsize=10)
    h = ax[1, 2].imshow(np.where(valid, np.clip(epe_a, 0, err_clip), np.nan), cmap="viridis",
                        vmin=0, vmax=err_clip)
    ax[1, 2].set_title("(g) Peta galat EPE asli [px]", fontsize=10)
    fig.colorbar(h, ax=ax[1, 2], fraction=0.025)
    h = ax[1, 3].imshow(d_epe, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[1, 3].set_title("(h) Selisih galat (selektif − asli); biru = membaik", fontsize=10)
    fig.colorbar(h, ax=ax[1, 3], fraction=0.025)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sensitivity_plot(path, rows: list[dict], base: dict, gmed: dict, passes: list[str]):
    """EPE validasi terhadap ambang tau (rel=0) untuk tiap pass."""
    fig, axes = plt.subplots(1, len(passes), figsize=(5.2 * len(passes), 3.6), squeeze=False)
    for ax, p in zip(axes[0], passes):
        rr = sorted([r for r in rows if r["pass"] == p and r["rel"] == 0.0], key=lambda r: r["tau"])
        ax.plot([r["tau"] for r in rr], [r["all"] for r in rr], "o-", label="Median selektif")
        ax.axhline(base[p], color="k", ls="--", label="SEA-RAFT asli")
        ax.axhline(gmed[p], color="tab:orange", ls=":", label="Median global 3×3")
        ax.set_xscale("log")
        ax.set_xlabel("Ambang τ [px]")
        ax.set_ylabel("EPE semua piksel [px]")
        ax.set_title(f"Validasi · {p}")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

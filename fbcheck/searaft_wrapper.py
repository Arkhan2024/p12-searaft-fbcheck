"""Pembungkus inferensi SEA-RAFT.

Logika `calc_flow` sama dengan `custom.py`/`evaluate.py` milik penulis
(princeton-vl/SEA-RAFT): gambar RGB float32 rentang 0-255, diperbesar
2**scale, model dipanggil dengan iters dari konfigurasi dan test_mode=True,
lalu aliran diperkecil kembali dan dikalikan 0.5**scale.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np


class SeaRaftEstimator:
    def __init__(self, searaft_dir: str, cfg: str, url: str | None = None,
                 ckpt: str | None = None, device: str = "cuda"):
        import torch

        self.torch = torch
        searaft_dir = os.path.abspath(searaft_dir)
        for p in (os.path.join(searaft_dir, "core"), searaft_dir):
            if p not in sys.path:
                sys.path.insert(0, p)
        from raft import RAFT  # noqa: E402  (modul dari repo SEA-RAFT)

        cfg_path = cfg if os.path.isabs(cfg) else os.path.join(searaft_dir, cfg)
        with open(cfg_path) as f:
            cfg_dict = json.load(f)
        args = argparse.Namespace(**cfg_dict)
        args.cfg, args.url, args.path = cfg_path, url, ckpt

        if device == "cuda" and not torch.cuda.is_available():
            print("[peringatan] CUDA tidak tersedia, memakai CPU (lambat).")
            device = "cpu"
        args.device = device
        self.device = torch.device(device)

        if ckpt:
            from utils.utils import load_ckpt  # noqa: E402
            model = RAFT(args)
            load_ckpt(model, ckpt)
        elif url:
            model = RAFT.from_pretrained(url, args=args)
        else:
            raise ValueError("Isi --url (HuggingFace) atau --ckpt (berkas .pth).")
        self.model = model.to(self.device).eval()
        self.args = args
        self.cfg_dict = cfg_dict
        self.searaft_dir = searaft_dir

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()

    def __call__(self, im1: np.ndarray, im2: np.ndarray):
        """im1, im2: uint8 RGB (H, W, 3). Mengembalikan (flow (H, W, 2), detik)."""
        torch = self.torch
        F = torch.nn.functional
        a = self.args
        with torch.no_grad():
            t1 = torch.tensor(im1, dtype=torch.float32).permute(2, 0, 1)[None].to(self.device)
            t2 = torch.tensor(im2, dtype=torch.float32).permute(2, 0, 1)[None].to(self.device)
            self._sync()
            t0 = time.perf_counter()
            img1 = F.interpolate(t1, scale_factor=2 ** a.scale, mode="bilinear", align_corners=False)
            img2 = F.interpolate(t2, scale_factor=2 ** a.scale, mode="bilinear", align_corners=False)
            output = self.model(img1, img2, iters=a.iters, test_mode=True)
            flow = output["flow"][-1]
            flow = F.interpolate(flow, scale_factor=0.5 ** a.scale, mode="bilinear",
                                 align_corners=False) * (0.5 ** a.scale)
            self._sync()
            dt = time.perf_counter() - t0
        return flow[0].permute(1, 2, 0).cpu().numpy().astype(np.float32), dt

    def env_info(self) -> dict:
        torch = self.torch
        try:
            commit = subprocess.check_output(["git", "-C", self.searaft_dir, "rev-parse", "HEAD"],
                                             text=True).strip()
        except Exception:
            commit = "tidak diketahui"
        info = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "searaft_commit": commit,
            "searaft_cfg": self.cfg_dict,
            "checkpoint": self.args.url or self.args.path,
        }
        return info


class DebugOracleEstimator:
    """HANYA untuk menguji kode tanpa GPU/model. Bukan hasil eksperimen.

    Gerak maju = acuan + derau, dengan satu blok yang sengaja dirusak.
    Gerak balik = negatif acuan (pendekatan untuk gerak translasi).
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self._gt = None

    def set_gt(self, gt: np.ndarray):
        self._gt = gt

    def __call__(self, im1, im2, backward: bool = False):
        gt = self._gt
        if backward:
            return (-gt).astype(np.float32), 0.0
        f = gt + self.rng.normal(0, 0.2, gt.shape).astype(np.float32)
        H, W = gt.shape[:2]
        f[H // 3:H // 3 + 6, W // 3:W // 3 + 6] += 5.0
        return f.astype(np.float32), 0.0

    def env_info(self) -> dict:
        return {"estimator": "debug_oracle (bukan SEA-RAFT)"}

"""Pembaca MPI-Sintel (set training) dan pembagian validasi/uji per adegan."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TAG_FLOAT = 202021.25

# Pembagian per adegan: semua sekuens dari adegan yang sama (mis. ambush_2..ambush_7)
# berada di bagian yang sama, sehingga klip dari video yang sama tidak tersebar.
DEFAULT_SPLIT = {
    "val": ["alley", "bamboo", "mountain", "temple"],
    "test": ["ambush", "bandage", "cave", "market", "shaman", "sleeping"],
}


def scene_of(seq: str) -> str:
    """'ambush_4' -> 'ambush'."""
    return seq.rsplit("_", 1)[0]


def load_split(path: str | None) -> dict:
    if path is None:
        return DEFAULT_SPLIT
    with open(path) as f:
        split = json.load(f)
    overlap = set(split["val"]) & set(split["test"])
    if overlap:
        raise ValueError(f"Adegan muncul di validasi dan uji: {sorted(overlap)}")
    return split


def find_training_root(root: str) -> Path:
    """Menerima folder Sintel, folder training, atau folder hasil unzip."""
    root = Path(root)
    for cand in [root, root / "training", root / "MPI-Sintel-complete" / "training",
                 root / "Sintel" / "training"]:
        if (cand / "flow").is_dir() and (cand / "clean").is_dir():
            return cand
    raise FileNotFoundError(f"Folder training Sintel tidak ditemukan di bawah {root}")


def read_flo(path) -> np.ndarray:
    with open(path, "rb") as f:
        tag = np.fromfile(f, np.float32, count=1)[0]
        if tag != TAG_FLOAT:
            raise ValueError(f"Berkas .flo tidak valid: {path}")
        w = int(np.fromfile(f, np.int32, count=1)[0])
        h = int(np.fromfile(f, np.int32, count=1)[0])
        data = np.fromfile(f, np.float32, count=2 * w * h)
    return data.reshape(h, w, 2)


def write_flo(path, flow: np.ndarray):
    h, w = flow.shape[:2]
    with open(path, "wb") as f:
        np.array([TAG_FLOAT], np.float32).tofile(f)
        np.array([w, h], np.int32).tofile(f)
        flow.astype(np.float32).tofile(f)


def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if m is None else (m > 127)


@dataclass
class Pair:
    dstype: str
    seq: str
    index: int          # nomor bingkai pertama (1-based, seperti nama berkas)
    img1: Path
    img2: Path
    flow: Path
    invalid: Path
    occ: Path

    @property
    def pid(self) -> str:
        return f"{self.dstype}/{self.seq}/{self.index:04d}"

    def load(self):
        """Mengembalikan (img1, img2, gt, valid, occ)."""
        im1 = read_rgb(self.img1)
        im2 = read_rgb(self.img2)
        gt = read_flo(self.flow)
        valid = np.isfinite(gt).all(-1) & (np.abs(gt).max(-1) < 1e3)
        inv = read_mask(self.invalid)
        if inv is not None:
            valid &= ~inv
        occ = read_mask(self.occ)
        return im1, im2, gt, valid, occ


def list_pairs(train_root: Path, dstype: str, scenes: list[str], stride: int = 1) -> list[Pair]:
    pairs = []
    img_root = train_root / dstype
    for seq in sorted(os.listdir(img_root)):
        if scene_of(seq) not in scenes:
            continue
        frames = sorted(p for p in os.listdir(img_root / seq) if p.endswith(".png"))
        for i in range(0, len(frames) - 1, stride):
            idx = int(frames[i].split("_")[1].split(".")[0])
            stem = f"frame_{idx:04d}"
            pairs.append(Pair(
                dstype=dstype, seq=seq, index=idx,
                img1=img_root / seq / frames[i], img2=img_root / seq / frames[i + 1],
                flow=train_root / "flow" / seq / f"{stem}.flo",
                invalid=train_root / "invalid" / seq / f"{stem}.png",
                occ=train_root / "occlusions" / seq / f"{stem}.png",
            ))
    return pairs

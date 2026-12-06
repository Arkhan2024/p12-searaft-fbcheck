"""Uji ujung-ke-ujung memakai Sintel tiruan kecil dan estimator debug (tanpa GPU/model)."""
import json

import cv2
import numpy as np

import run_experiment
from fbcheck.sintel import list_pairs, read_flo, write_flo


def make_fake_sintel(root, seqs=("alley_1", "temple_2", "ambush_4"), n_frames=4, H=40, W=56):
    rng = np.random.default_rng(0)
    tr = root / "training"
    for seq in seqs:
        for sub in ("clean", "final", "flow", "invalid", "occlusions"):
            (tr / sub / seq).mkdir(parents=True, exist_ok=True)
        for i in range(1, n_frames + 1):
            img = (rng.random((H, W, 3)) * 255).astype(np.uint8)
            for p in ("clean", "final"):
                cv2.imwrite(str(tr / p / seq / f"frame_{i:04d}.png"), img)
            if i < n_frames:
                gt = np.zeros((H, W, 2), np.float32)
                gt[..., 0] = 1.5
                gt[8:20, 8:20] = (45.0, 3.0)        # gerak besar
                write_flo(tr / "flow" / seq / f"frame_{i:04d}.flo", gt)
                inv = np.zeros((H, W), np.uint8)
                inv[0, :] = 255
                cv2.imwrite(str(tr / "invalid" / seq / f"frame_{i:04d}.png"), inv)
                occ = np.zeros((H, W), np.uint8)
                occ[10:14, 30:40] = 255
                cv2.imwrite(str(tr / "occlusions" / seq / f"frame_{i:04d}.png"), occ)
    return root


def test_flo_roundtrip(tmp_path):
    f = np.random.default_rng(1).normal(size=(5, 7, 2)).astype(np.float32)
    write_flo(tmp_path / "a.flo", f)
    np.testing.assert_array_equal(read_flo(tmp_path / "a.flo"), f)


def test_split_lists_only_requested_scenes(tmp_path):
    root = make_fake_sintel(tmp_path)
    pairs = list_pairs(root / "training", "clean", ["alley", "temple"])
    assert {p.seq for p in pairs} == {"alley_1", "temple_2"}
    assert len(pairs) == 6 and pairs[0].flow.name == "frame_0001.flo"


def test_val_then_test_end_to_end(tmp_path):
    root = make_fake_sintel(tmp_path)
    out_val = tmp_path / "val"
    s = run_experiment.main(["--sintel_root", str(root), "--split", "val", "--estimator", "debug_oracle",
                             "--taus", "1", "2", "4", "--out", str(out_val), "--warmup", "0"])
    tj = json.load(open(out_val / "tau.json"))
    assert tj["tau"] in (1.0, 2.0, 4.0)
    g = s["scopes"]["gabungan"]
    best = next(d for d in g["C"] if d["tau"] == tj["tau"])
    # blok yang dirusak (+5 px) harus terdeteksi dan diperbaiki
    assert best["all"] < g["A"]["all"]
    assert best["premis_epeA_tertandai"] > best["premis_epeA_lolos"]
    for f in ("results.md", "summary.json", "per_pair.csv", "per_variant.csv", "env.json"):
        assert (out_val / f).exists()
    assert (out_val / "figures" / "sensitivitas_ambang.png").exists()
    assert len(list((out_val / "figures").glob("*__*.png"))) >= 2

    out_test = tmp_path / "test"
    s2 = run_experiment.main(["--sintel_root", str(root), "--split", "test", "--estimator", "debug_oracle",
                              "--tau_file", str(out_val / "tau.json"), "--out", str(out_test)])
    assert s2["chosen"]["tau"] == tj["tau"]
    assert len(s2["scopes"]["gabungan"]["C"]) == 1
    assert s2["scopes"]["clean"]["pairs"] == 3       # hanya ambush_4


def test_no_correction_mode(tmp_path):
    root = make_fake_sintel(tmp_path)
    s = run_experiment.main(["--sintel_root", str(root), "--split", "val", "--estimator", "debug_oracle",
                             "--no_correction", "--passes", "final", "--out", str(tmp_path / "o")])
    assert s["scopes"]["final"]["C"] == []

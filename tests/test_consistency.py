import numpy as np
import pytest

from fbcheck.consistency import (bilinear_sample, global_median, round_trip_residual,
                                 selective_median, threshold_map)
from fbcheck.metrics import epe_map, motion_boundary_mask


def const_flow(H, W, u, v):
    f = np.zeros((H, W, 2), np.float32)
    f[..., 0], f[..., 1] = u, v
    return f


def test_bilinear_exact_on_linear_field():
    H, W = 6, 9
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    field = np.stack([2 * xs + 1, 3 * ys - 2], -1)
    x = np.array([[0.5, 3.25, 7.9]], np.float32)
    y = np.array([[0.0, 2.5, 4.75]], np.float32)
    val, ok = bilinear_sample(field, x, y)
    assert ok.all()
    np.testing.assert_allclose(val[..., 0], 2 * x + 1, atol=1e-5)
    np.testing.assert_allclose(val[..., 1], 3 * y - 2, atol=1e-5)


def test_bilinear_out_of_bounds_flag():
    field = np.zeros((4, 4, 2), np.float32)
    _, ok = bilinear_sample(field, np.array([-0.1, 0.0, 3.0, 3.01]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert ok.tolist() == [False, True, True, False]


def test_residual_zero_for_consistent_translation_and_nan_outside():
    H, W = 10, 12
    fwd = const_flow(H, W, 2.0, 1.0)
    bwd = const_flow(H, W, -2.0, -1.0)
    r = round_trip_residual(fwd, bwd)
    inside = np.zeros((H, W), bool)
    inside[:H - 1, :W - 2] = True          # x+2 <= W-1 dan y+1 <= H-1
    assert np.allclose(r[inside], 0.0, atol=1e-6)
    assert np.isnan(r[~inside]).all()


def test_package_worked_example():
    # Piksel di posisi 10 bergerak +4 ke 14; gerak balik di 14 hanya -1 -> tiba di 13, meleset 3 px.
    H, W = 3, 20
    fwd = const_flow(H, W, 4.0, 0.0)
    bwd = const_flow(H, W, -4.0, 0.0)
    bwd[:, 14, 0] = -1.0
    r = round_trip_residual(fwd, bwd)
    assert r[1, 10] == pytest.approx(3.0)
    assert r[1, 9] == pytest.approx(0.0)      # tujuan 13, gerak balik -4 -> konsisten


def test_selective_median_rules():
    H, W = 5, 5
    fwd = const_flow(H, W, 1.0, 2.0)
    fwd[2, 2] = (9.0, -9.0)                    # dugaan salah di tengah
    res = np.zeros((H, W), np.float32)
    res[2, 2] = 5.0                            # gagal uji
    out, info = selective_median(fwd, res, tau=2.0)
    assert info["flagged"][2, 2] and info["corrected"][2, 2]
    np.testing.assert_allclose(out[2, 2], [1.0, 2.0])
    assert info["flagged"].sum() == 1
    np.testing.assert_array_equal(np.delete(out.reshape(-1, 2), 12, 0), np.delete(fwd.reshape(-1, 2), 12, 0))


def test_selective_median_needs_three_consistent_neighbors():
    H, W = 3, 3
    fwd = const_flow(H, W, 0.0, 0.0)
    fwd[1, 1] = (7.0, 7.0)
    res = np.full((H, W), 10.0, np.float32)    # semua tetangga gagal uji ...
    res[0, 0] = res[0, 1] = 0.5                # ... kecuali dua
    out, info = selective_median(fwd, res, tau=1.0)
    assert info["flagged"][1, 1] and not info["corrected"][1, 1]
    np.testing.assert_allclose(out[1, 1], [7.0, 7.0])     # prediksi awal dipertahankan
    res[0, 2] = 1.0                            # tepat sama dengan ambang -> konsisten
    out, info = selective_median(fwd, res, tau=1.0)
    assert info["corrected"][1, 1] and info["n_consistent"][1, 1] == 3


def test_median_is_componentwise_over_consistent_neighbors_only():
    H, W = 3, 3
    fwd = np.zeros((H, W, 2), np.float32)
    vals = {(0, 0): (1, 10), (0, 1): (2, 30), (0, 2): (3, 20), (1, 0): (100, 100)}
    for (y, x), v in vals.items():
        fwd[y, x] = v
    res = np.full((H, W), 9.0, np.float32)
    for y, x in [(0, 0), (0, 1), (0, 2)]:
        res[y, x] = 0.0                        # hanya tiga tetangga atas yang konsisten
    out, info = selective_median(fwd, res, tau=1.0)
    np.testing.assert_allclose(out[1, 1], [2.0, 20.0])  # median u dan median v terpisah


def test_invalid_check_is_never_corrected_nor_used_as_neighbor():
    H, W = 3, 3
    fwd = const_flow(H, W, 1.0, 1.0)
    res = np.zeros((H, W), np.float32)
    res[1, 1] = np.nan
    out, info = selective_median(fwd, res, tau=1.0)
    assert not info["flagged"][1, 1]
    res2 = np.full((H, W), np.nan, np.float32)
    res2[1, 1] = 5.0
    _, info2 = selective_median(fwd, res2, tau=1.0)
    assert info2["flagged"][1, 1] and info2["n_consistent"][1, 1] == 0


def test_relative_threshold_scales_with_motion():
    fwd = const_flow(2, 2, 30.0, 40.0)            # |f| = 50
    thr = threshold_map(fwd, 1.0, 0.05)
    assert np.allclose(thr, 3.5)


def test_global_median_removes_impulse_and_keeps_constant():
    f = const_flow(7, 7, 3.0, -1.0)
    f[3, 3] = (50.0, 50.0)
    g = global_median(f)
    np.testing.assert_allclose(g, const_flow(7, 7, 3.0, -1.0))


def test_epe_and_boundary():
    gt = const_flow(4, 6, 0.0, 0.0)
    gt[:, 3:] = (5.0, 0.0)
    pred = gt.copy()
    pred[0, 0] = (3.0, 4.0)
    assert epe_map(pred, gt)[0, 0] == pytest.approx(5.0)
    mb = motion_boundary_mask(gt, dilate=0)
    assert mb[:, 2].all() and mb[:, 3].all() and not mb[:, 0].any()

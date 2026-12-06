#!/usr/bin/env python3
"""Eksperimen P12: SEA-RAFT asli vs median global vs median selektif pada MPI-Sintel.

Validasi (memilih ambang):
    python run_experiment.py --sintel_root /content/Sintel --split val \
        --searaft_dir SEA-RAFT --cfg config/eval/sintel-M.json \
        --url MemorySlices/Tartan-C-T432x960-M --out results/val

Uji (Tahap 3, ambang dibekukan dari validasi):
    python run_experiment.py --sintel_root /content/Sintel --split test \
        --tau_file results/val/tau.json --out results/test

Keluaran: env.json, summary.json, results.md, per_pair.csv, per_variant.csv,
tau.json (khusus validasi), dan gambar di <out>/figures/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fbcheck import __version__  # noqa: E402
from fbcheck import viz  # noqa: E402
from fbcheck.consistency import (NeighborCache, global_median,  # noqa: E402
                                 round_trip_residual, selective_median)
from fbcheck.metrics import Accumulator, LARGE_MOTION_PX, epe_map, region_masks  # noqa: E402
from fbcheck.sintel import find_training_root, list_pairs, load_split  # noqa: E402

ALL = "gabungan"   # kunci untuk clean+final digabung
REGIONS = ["all", "s40", "occ", "noc", "mb"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sintel_root", required=True, help="Folder MPI-Sintel (berisi training/).")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--split_file", default=None, help="JSON {'val': [...adegan], 'test': [...]}.")
    p.add_argument("--passes", nargs="+", default=["clean", "final"], choices=["clean", "final"])
    p.add_argument("--searaft_dir", default="SEA-RAFT", help="Folder hasil git clone SEA-RAFT.")
    p.add_argument("--cfg", default="config/eval/sintel-M.json")
    p.add_argument("--url", default="MemorySlices/Tartan-C-T432x960-M",
                   help="Checkpoint HuggingFace (C+T, belum melihat Sintel).")
    p.add_argument("--ckpt", default=None, help="Alternatif: berkas .pth lokal.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--taus", nargs="+", type=float,
                   default=[0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20],
                   help="Kandidat ambang (px) yang dicoba pada validasi.")
    p.add_argument("--rels", nargs="+", type=float, default=[0.0],
                   help="Eksplorasi: ambang = tau + rel*|f|. 0 = ambang tunggal.")
    p.add_argument("--min_neighbors", type=int, default=3)
    p.add_argument("--tau_file", default=None, help="Wajib untuk --split test.")
    p.add_argument("--stride", type=int, default=1, help="Ambil tiap pasangan ke-k (uji cepat).")
    p.add_argument("--max_pairs", type=int, default=None, help="Batasi pasangan per pass (uji cepat).")
    p.add_argument("--warmup", type=int, default=3, help="Pasangan awal yang tidak dihitung waktunya.")
    p.add_argument("--no_correction", action="store_true",
                   help="Matikan modul koreksi: hanya SEA-RAFT asli (dan median global).")
    p.add_argument("--estimator", choices=["searaft", "debug_oracle"], default="searaft",
                   help="debug_oracle hanya untuk menguji kode tanpa model.")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def build_estimator(a):
    if a.estimator == "debug_oracle":
        from fbcheck.searaft_wrapper import DebugOracleEstimator
        return DebugOracleEstimator()
    from fbcheck.searaft_wrapper import SeaRaftEstimator
    return SeaRaftEstimator(a.searaft_dir, a.cfg, url=None if a.ckpt else a.url,
                            ckpt=a.ckpt, device=a.device)


def vkey(tau, rel):
    return ("C", float(tau), float(rel))


def vname(tau, rel):
    return f"τ={tau:g}" + (f", rel={rel:g}" if rel else "")


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out or f"results/{a.split}")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "examples").mkdir(parents=True, exist_ok=True)

    split = load_split(a.split_file)
    scenes = split[a.split]
    root = find_training_root(a.sintel_root)

    if a.no_correction:
        variants = []
    elif a.split == "test":
        if not a.tau_file:
            raise SystemExit("Untuk --split test, berikan --tau_file dari hasil validasi.")
        tj = json.load(open(a.tau_file))
        variants = [(float(tj["tau"]), float(tj.get("rel", 0.0)))]
        a.min_neighbors = int(tj.get("min_neighbors", a.min_neighbors))
    else:
        variants = [(t, r) for r in a.rels for t in a.taus]

    est = build_estimator(a)
    is_oracle = a.estimator == "debug_oracle"

    env = {
        "fbcheck_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "split": a.split, "scenes": scenes, "split_definition": split,
        "passes": a.passes, "stride": a.stride, "max_pairs": a.max_pairs,
        "taus": a.taus if a.split == "val" else None, "rels": a.rels,
        "variants": variants, "min_neighbors": a.min_neighbors,
        "large_motion_px": LARGE_MOTION_PX, "sintel_training_root": str(root),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv,
    }
    env.update(est.env_info())
    json.dump(env, open(out / "env.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: env[k] for k in ("split", "scenes", "passes") if k in env}, ensure_ascii=False))

    acc = Accumulator()
    cnt = defaultdict(int)                 # penghitung piksel (berubah, tertandai, dst.)
    times = defaultdict(list)
    pair_rows, var_rows = [], []
    n_done = 0

    for dstype in a.passes:
        pairs = list_pairs(root, dstype, scenes, a.stride)
        if a.max_pairs:
            pairs = pairs[:a.max_pairs]
        by_seq = defaultdict(list)
        for p in pairs:
            by_seq[p.seq].append(p)
        example_ids = {v[len(v) // 2].pid for v in by_seq.values()}
        print(f"[{dstype}] {len(pairs)} pasangan dari {len(by_seq)} sekuens")

        for k, pair in enumerate(pairs):
            im1, im2, gt, valid, occ = pair.load()
            regions = region_masks(gt, valid, occ)
            npix = valid.size

            if is_oracle:
                est.set_gt(gt)
                fwd, t_f = est(im1, im2)
                bwd, t_b = est(im2, im1, backward=True)
            else:
                fwd, t_f = est(im1, im2)
                bwd, t_b = est(im2, im1)

            t0 = time.perf_counter()
            res = round_trip_residual(fwd, bwd)
            t_res = time.perf_counter() - t0

            epe_a = epe_map(fwd, gt)
            t0 = time.perf_counter()
            f_b = global_median(fwd)
            t_gmed = time.perf_counter() - t0
            epe_b = epe_map(f_b, gt)
            changed_b = int(np.any(f_b != fwd, axis=-1).sum())

            for scope in (dstype, ALL):
                acc.add((scope, "A"), epe_a, regions)
                acc.add((scope, "B"), epe_b, regions)
                cnt[(scope, "pixels")] += npix
                cnt[(scope, "pairs")] += 1
                cnt[(scope, "B", "changed")] += changed_b
                cnt[(scope, "invalid_check")] += int(np.isnan(res).sum())
                cnt[(scope, "valid")] += int(valid.sum())
                cnt[(scope, "s40")] += int(regions["s40"].sum())

            t0 = time.perf_counter()
            cache = NeighborCache(fwd, res) if variants else None
            t_cache = time.perf_counter() - t0

            mA = float(epe_a[valid].mean()) if valid.any() else float("nan")
            row = {"pair": pair.pid, "pass": dstype, "seq": pair.seq, "frame": pair.index,
                   "n_valid": int(valid.sum()), "n_s40": int(regions["s40"].sum()),
                   "epe_A": mA, "epe_B": float(epe_b[valid].mean()) if valid.any() else float("nan"),
                   "epe_A_s40": float(epe_a[regions["s40"]].mean()) if regions["s40"].any() else float("nan"),
                   "pct_invalid_check": float(np.isnan(res).mean() * 100),
                   "t_fwd_ms": t_f * 1e3, "t_bwd_ms": t_b * 1e3, "t_res_ms": t_res * 1e3,
                   "t_gmed_ms": t_gmed * 1e3, "t_cache_ms": t_cache * 1e3}
            pair_rows.append(row)

            for tau, rel in variants:
                t0 = time.perf_counter()
                f_c, info = selective_median(fwd, res, tau, rel, a.min_neighbors, cache)
                t_c = time.perf_counter() - t0
                epe_c = epe_map(f_c, gt)
                fl, co = info["flagged"], info["corrected"]
                ok = np.isfinite(res) & ~fl
                key = vkey(tau, rel)
                for scope in (dstype, ALL):
                    acc.add((scope,) + key, epe_c, regions)
                    acc.add_scalar((scope,) + key, "premis_tertandai",
                                   epe_a[fl & valid].sum(dtype=np.float64), int((fl & valid).sum()))
                    acc.add_scalar((scope,) + key, "premis_lolos",
                                   epe_a[ok & valid].sum(dtype=np.float64), int((ok & valid).sum()))
                    cnt[(scope,) + key + ("flagged",)] += int(fl.sum())
                    cnt[(scope,) + key + ("changed",)] += int(np.any(f_c != fwd, axis=-1).sum())
                if n_done >= a.warmup:
                    times[(dstype,) + key].append(t_cache + t_c)
                var_rows.append({"pair": pair.pid, "pass": dstype, "tau": tau, "rel": rel,
                                 "epe_C": float(epe_c[valid].mean()) if valid.any() else float("nan"),
                                 "epe_A": mA,
                                 "pct_flagged": float(fl.mean() * 100),
                                 "pct_corrected": float(co.mean() * 100),
                                 "t_correct_ms": (t_cache + t_c) * 1e3})

            if n_done >= a.warmup:
                for nm, v in (("fwd", t_f), ("bwd", t_b), ("res", t_res), ("gmed", t_gmed)):
                    times[(dstype, nm)].append(v)

            if pair.pid in example_ids:
                np.savez_compressed(out / "examples" / (pair.pid.replace("/", "__") + ".npz"),
                                    img1=im1, gt=gt.astype(np.float16), fwd=fwd, res=res,
                                    valid=valid, pid=pair.pid)
            n_done += 1
            if (k + 1) % 25 == 0 or k + 1 == len(pairs):
                print(f"  [{dstype}] {k + 1}/{len(pairs)}  EPE asli sejauh ini = "
                      f"{acc.mean((dstype, 'A'), 'all'):.3f}", flush=True)

    # ------------------------------------------------------------------ ringkasan
    scopes = list(a.passes) + ([ALL] if len(a.passes) > 1 else [])

    def method_summary(scope, key, changed_key=None):
        d = {r: acc.mean((scope,) + key, r) for r in REGIONS}
        d.update({f"n_{r}": acc.count((scope,) + key, r) for r in REGIONS})
        if changed_key is not None:
            d["pct_changed"] = 100.0 * cnt[(scope,) + changed_key] / max(cnt[(scope, "pixels")], 1)
        return d

    summary = {"split": a.split, "scopes": {}}
    for s in scopes:
        S = {"pairs": cnt[(s, "pairs")], "pixels": cnt[(s, "pixels")], "valid": cnt[(s, "valid")],
             "s40_pixels": cnt[(s, "s40")],
             "pct_invalid_check": 100.0 * cnt[(s, "invalid_check")] / max(cnt[(s, "pixels")], 1),
             "A": method_summary(s, ("A",)), "B": method_summary(s, ("B",), ("B", "changed")),
             "C": []}
        S["A"]["pct_changed"] = 0.0
        for tau, rel in variants:
            key = vkey(tau, rel)
            d = method_summary(s, key, key + ("changed",))
            d.update({"tau": tau, "rel": rel,
                      "pct_flagged": 100.0 * cnt[(s,) + key + ("flagged",)] / max(cnt[(s, "pixels")], 1),
                      "premis_epeA_tertandai": acc.mean((s,) + key, "premis_tertandai"),
                      "premis_epeA_lolos": acc.mean((s,) + key, "premis_lolos")})
            S["C"].append(d)
        summary["scopes"][s] = S

    tsum = {}
    for p in a.passes:
        tsum[p] = {nm: float(np.mean(times[(p, nm)]) * 1e3) if times[(p, nm)] else float("nan")
                   for nm in ("fwd", "bwd", "res", "gmed")}
        for tau, rel in variants:
            v = times[(p,) + vkey(tau, rel)]
            tsum[p][f"correct_{vname(tau, rel)}"] = float(np.mean(v) * 1e3) if v else float("nan")
    summary["times_ms"] = tsum

    # pilih ambang (validasi saja)
    chosen = None
    if variants:
        sel_scope = ALL if len(a.passes) > 1 else a.passes[0]
        if a.split == "val":
            best = min(summary["scopes"][sel_scope]["C"], key=lambda d: (d["all"], -d["tau"]))
            chosen = (best["tau"], best["rel"])
            tj = {"tau": best["tau"], "rel": best["rel"], "min_neighbors": a.min_neighbors,
                  "criterion": f"EPE semua piksel validasi terendah ({sel_scope}, berbobot piksel)",
                  "val_epe_all": best["all"], "val_epe_asli": summary["scopes"][sel_scope]["A"]["all"],
                  "checkpoint": env.get("checkpoint")}
            json.dump(tj, open(out / "tau.json", "w"), indent=2, ensure_ascii=False)
        else:
            chosen = variants[0]
        summary["chosen"] = {"tau": chosen[0], "rel": chosen[1]}

        # uji berpasangan per pasangan bingkai: selisih EPE (C* - A)
        from scipy.stats import wilcoxon
        paired = {}
        for s in scopes:
            dd = np.array([r["epe_C"] - r["epe_A"] for r in var_rows
                           if r["tau"] == chosen[0] and r["rel"] == chosen[1]
                           and (s == ALL or r["pass"] == s) and np.isfinite(r["epe_C"])])
            entry = {"n_pairs": int(dd.size), "mean_delta": float(dd.mean()) if dd.size else None,
                     "median_delta": float(np.median(dd)) if dd.size else None,
                     "pct_pairs_better": float((dd < 0).mean() * 100) if dd.size else None,
                     "pct_pairs_worse": float((dd > 0).mean() * 100) if dd.size else None}
            nz = dd[dd != 0]
            if nz.size >= 10:
                entry["wilcoxon_p_one_sided_better"] = float(wilcoxon(nz, alternative="less").pvalue)
            paired[s] = entry
        summary["paired_delta_C_minus_A"] = paired

    json.dump(summary, open(out / "summary.json", "w"), indent=2, ensure_ascii=False)
    for name, rows in (("per_pair.csv", pair_rows), ("per_variant.csv", var_rows)):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    # ------------------------------------------------------------------ tabel markdown
    L = [f"# Hasil P12 SEA-RAFT — split **{a.split}**", "",
         f"Checkpoint: `{env.get('checkpoint')}` · GPU: {env.get('gpu', '-')} · "
         f"commit SEA-RAFT: `{env.get('searaft_commit', '-')}`", ""]
    if chosen:
        L.append(f"Ambang terpilih: **{vname(*chosen)}**, minimal {a.min_neighbors} tetangga konsisten.")
        L.append("")
    L += ["## Tabel 1. Perbandingan metode", "",
          "| Pass | Metode | EPE semua | EPE gerak besar (s40+) | Piksel berubah | Waktu tambahan / pasangan |",
          "|---|---|---|---|---|---|"]
    for s in scopes:
        S = summary["scopes"][s]
        tadd = lambda nm: (np.mean([tsum[p][nm] for p in a.passes]) if s == ALL else tsum[s][nm])  # noqa: E731
        L.append(f"| {s} | SEA-RAFT asli | {fmt(S['A']['all'])} | {fmt(S['A']['s40'])} | 0% | "
                 f"0 (inferensi maju {fmt(tadd('fwd'), 1)} ms) |")
        L.append(f"| {s} | Median global 3×3 | {fmt(S['B']['all'])} | {fmt(S['B']['s40'])} | "
                 f"{fmt(S['B']['pct_changed'], 2)}% | {fmt(tadd('gmed'), 1)} ms |")
        if chosen:
            d = next(x for x in S["C"] if (x["tau"], x["rel"]) == chosen)
            tc = tadd(f"correct_{vname(*chosen)}")
            L.append(f"| {s} | Median selektif ({vname(*chosen)}) | {fmt(d['all'])} | {fmt(d['s40'])} | "
                     f"{fmt(d['pct_changed'], 2)}% | {fmt(tadd('bwd') + tadd('res') + tc, 1)} ms "
                     f"(balik {fmt(tadd('bwd'), 1)} + residual {fmt(tadd('res'), 1)} + koreksi {fmt(tc, 1)}) |")
    L += ["", f"Jumlah pasangan dan piksel: " + "; ".join(
        f"{s}: {summary['scopes'][s]['pairs']} pasangan, {summary['scopes'][s]['s40_pixels']:,} piksel gerak besar "
        f"({100 * summary['scopes'][s]['s40_pixels'] / max(summary['scopes'][s]['valid'], 1):.2f}% piksel valid)"
        for s in scopes), ""]

    if variants:
        L += ["## Tabel 2. Pengaruh ambang dan pemeriksaan premis", "",
              "| Pass | Ambang | Piksel tertandai | Piksel berubah | EPE semua | EPE s40+ | "
              "EPE asli piksel tertandai | EPE asli piksel lolos |", "|---|---|---|---|---|---|---|---|"]
        for s in scopes:
            for d in sorted(summary["scopes"][s]["C"], key=lambda x: (x["rel"], x["tau"])):
                L.append(f"| {s} | {vname(d['tau'], d['rel'])} | {fmt(d['pct_flagged'], 2)}% | "
                         f"{fmt(d['pct_changed'], 2)}% | {fmt(d['all'])} | {fmt(d['s40'])} | "
                         f"{fmt(d['premis_epeA_tertandai'])} | {fmt(d['premis_epeA_lolos'])} |")
        L.append("")
        L += ["## Tabel 3. EPE per wilayah (metode terpilih)", "",
              "| Pass | Metode | Teroklusi | Tidak teroklusi | Dekat batas gerak |", "|---|---|---|---|---|"]
        for s in scopes:
            S = summary["scopes"][s]
            d = next(x for x in S["C"] if (x["tau"], x["rel"]) == chosen)
            for nm, m in (("SEA-RAFT asli", S["A"]), ("Median global", S["B"]), ("Median selektif", d)):
                L.append(f"| {s} | {nm} | {fmt(m['occ'])} | {fmt(m['noc'])} | {fmt(m['mb'])} |")
        L.append("")
        L += ["## Uji berpasangan per pasangan bingkai (median selektif − asli)", "",
              "| Pass | Pasangan | Rata-rata ΔEPE | Median ΔEPE | Membaik | Memburuk | p (Wilcoxon, satu sisi) |",
              "|---|---|---|---|---|---|---|"]
        for s, e in summary["paired_delta_C_minus_A"].items():
            L.append(f"| {s} | {e['n_pairs']} | {fmt(e['mean_delta'], 4)} | {fmt(e['median_delta'], 4)} | "
                     f"{fmt(e['pct_pairs_better'], 1)}% | {fmt(e['pct_pairs_worse'], 1)}% | "
                     f"{fmt(e.get('wilcoxon_p_one_sided_better'), 4)} |")
        L.append("")
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ------------------------------------------------------------------ gambar
    if variants and a.split == "val" and len(a.taus) > 1:
        rows = [{"pass": s, **d} for s in a.passes for d in summary["scopes"][s]["C"]]
        viz.sensitivity_plot(out / "figures" / "sensitivitas_ambang.png", rows,
                             {s: summary["scopes"][s]["A"]["all"] for s in a.passes},
                             {s: summary["scopes"][s]["B"]["all"] for s in a.passes}, a.passes)
    if chosen:
        for npz in sorted((out / "examples").glob("*.npz")):
            z = np.load(npz)
            fwd, res, gt, valid = z["fwd"], z["res"], z["gt"].astype(np.float32), z["valid"]
            f_c, info = selective_median(fwd, res, chosen[0], chosen[1], a.min_neighbors)
            viz.example_figure(out / "figures" / (npz.stem + ".png"), z["img1"], gt, fwd, f_c, res,
                               info["flagged"], info["corrected"], epe_map(fwd, gt), epe_map(f_c, gt),
                               valid, title=f"{z['pid']} · {a.split}", tau=chosen[0])
    print(f"\nSelesai. Hasil di {out.resolve()}")
    return summary


if __name__ == "__main__":
    main()

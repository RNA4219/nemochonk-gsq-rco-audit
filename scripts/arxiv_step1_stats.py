"""arXiv Upgrade Phase 1A: 10,000-resample permutation p-values and bootstrap 95% CIs
for Step 1 partial correlations (layer_depth controlled) and LODO coverage gap.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import random

OUT = pathlib.Path(r"<LOCAL_PATH>")
RMAP = pathlib.Path(r"<LOCAL_PATH>")

def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0

def partial_r(x: list[float], y: list[float], z: list[float]) -> float:
    rxy, rxz, ryz = pearson(x, y), pearson(x, z), pearson(y, z)
    denom = math.sqrt(max(1e-18, (1.0 - rxz * rxz) * (1.0 - ryz * ryz)))
    return (rxy - rxz * ryz) / denom

def ranks(v: list[float]) -> list[float]:
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
            j += 1
        rv = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[o[k]] = rv
        i = j + 1
    return r

def resid(v: list[float], z: list[float]) -> list[float]:
    mz = sum(z) / len(z)
    mv = sum(v) / len(v)
    denom = sum((a - mz) ** 2 for a in z)
    slope = sum((a - mz) * (b - mv) for a, b in zip(z, v)) / denom if denom > 0 else 0.0
    intercept = mv - slope * mz
    return [b - (intercept + slope * a) for a, b in zip(z, v)]

def perm_and_boot_partial(x: list[float], y: list[float], z: list[float], n_iter: int = 10000, seed: int = 42):
    rng = random.Random(seed)
    n = len(x)
    obs_raw = pearson(x, y)
    obs_par = partial_r(x, y, z)
    # Freedman-Lane residual permutation test for partial correlation
    rx = resid(x, z)
    ry = resid(y, z)
    cnt_par = 0
    cnt_raw = 0
    for _ in range(n_iter):
        idx = list(range(n))
        rng.shuffle(idx)
        ry_p = [ry[i] for i in idx]
        if abs(pearson(rx, ry_p)) >= abs(obs_par) - 1e-12:
            cnt_par += 1
        y_p = [y[i] for i in idx]
        if abs(pearson(x, y_p)) >= abs(obs_raw) - 1e-12:
            cnt_raw += 1
    # Bootstrap 95% CI
    boots_par = []
    boots_raw = []
    for _ in range(n_iter):
        bidx = [rng.randrange(n) for _ in range(n)]
        xb = [x[i] for i in bidx]
        yb = [y[i] for i in bidx]
        zb = [z[i] for i in bidx]
        boots_raw.append(pearson(xb, yb))
        boots_par.append(partial_r(xb, yb, zb))
    boots_raw.sort()
    boots_par.sort()
    lo, hi = int(0.025 * n_iter), int(0.975 * n_iter)
    return {
        "raw_r": round(obs_raw, 4),
        "raw_perm_p": round((cnt_raw + 1) / (n_iter + 1), 5),
        "raw_ci95": [round(boots_raw[lo], 4), round(boots_raw[hi], 4)],
        "partial_r_given_depth": round(obs_par, 4),
        "partial_perm_p": round((cnt_par + 1) / (n_iter + 1), 5),
        "partial_ci95": [round(boots_par[lo], 4), round(boots_par[hi], 4)],
    }

def main():
    rows = list(csv.DictReader((OUT / "layer_correspondence.csv").open(encoding="utf-8")))
    z = [float(r["layer_id_gguf_blk"]) for r in rows]

    out = {"n_layers": len(rows), "n_iter": 10000, "seed": 42, "pearson": {}, "spearman": {}}
    for rung in ("IQ2_XXS", "IQ2_XS", "IQ2_M", "IQ3_XXS"):
        y = [float(r[f"{rung}_mean_bpw"]) for r in rows]
        out["pearson"][rung] = {}
        out["spearman"][rung] = {}
        for col in ("decode_gini", "decode_top64_share", "prefill_gini", "prefill_decode_pearson_r"):
            x = [float(r[col]) for r in rows]
            out["pearson"][rung][col] = perm_and_boot_partial(x, y, z, n_iter=10000, seed=42)
            out["spearman"][rung][col] = perm_and_boot_partial(ranks(x), ranks(y), ranks(z), n_iter=10000, seed=42)
            pr = out["pearson"][rung][col]
            sp = out["spearman"][rung][col]
            print(f"{rung:7s} {col:24s} | raw={pr['raw_r']:+.3f} (p={pr['raw_perm_p']:.4f}) | "
                  f"par_r={pr['partial_r_given_depth']:+.3f} CI={pr['partial_ci95']} p={pr['partial_perm_p']:.4f} | "
                  f"par_rho={sp['partial_r_given_depth']:+.3f} CI={sp['partial_ci95']} p={sp['partial_perm_p']:.4f}")

    # LODO coverage across budgets with exact gain over naive
    emap = json.loads((RMAP / "results" / "expert_map.json").read_text(encoding="utf-8"))
    doms = ["ja", "code", "en_math", "tools_reasoning"]
    dd = {}
    for d in doms:
        for g in emap["groups"]:
            if g["scope"] == "phase_domain" and g["phase"] == "decode" and g["domain"] == d:
                dd[d] = {int(l["layer_id"]): l["counts"] for l in g["layers"]}
    bpe = {int(r["layer_id_gguf_blk"]): int(r["IQ2_XS_bytes_per_expert"]) for r in rows}
    lids = sorted(bpe.keys())
    sum_bpe = sum(bpe.values())
    lodo = []
    for bgib in (10.0, 12.0, 14.0, 16.0, 18.0, 20.0):
        k = min(512, int(bgib * (1024 ** 3)) // sum_bpe)
        rec = {"budget_gib": bgib, "k_per_layer": k, "domains": {}}
        for hold in doms:
            tr = [d for d in doms if d != hold]
            hit_m = 0; hit_n = 0; tot = 0
            for lid in lids:
                tc = [sum(dd[d][lid][e] for d in tr) for e in range(512)]
                top_e = sorted(range(512), key=lambda e: (-tc[e], e))[:k]
                hc = dd[hold][lid]
                hit_m += sum(hc[e] for e in top_e)
                hit_n += sum(hc[e] for e in range(k))
                tot += sum(hc)
            rec["domains"][hold] = {
                "naive_pct": round(hit_n / tot * 100, 2),
                "lodo_map_pct": round(hit_m / tot * 100, 2),
                "gain_pt": round((hit_m - hit_n) / tot * 100, 2),
            }
        lodo.append(rec)
    out["lodo_coverage_iq2xs_bytes"] = lodo
    dst = OUT / "arxiv_step1_stats.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", dst)

if __name__ == "__main__":
    main()

"""Audit Top-1 vs Top-2 logit margins across 17,085 teacher-forced Decode positions
and measure Top-1 flip probability conditioned on native MXFP4 margin z_(1) - z_(2).
"""
from __future__ import annotations

import csv
import json
import pathlib
import struct
import numpy as np


def load_logits_bin(path: pathlib.Path):
    out = {}
    data = path.read_bytes()
    off, n = 0, len(data)
    while off + 16 <= n:
        s_idx, pos, topn, lse = struct.unpack_from("<3if", data, off)
        off += 16
        pairs = []
        for _ in range(topn):
            tid, val = struct.unpack_from("<if", data, off)
            off += 8
            pairs.append((tid, val))
        out[(s_idx, pos)] = (lse, pairs)
    return out


def main():
    work = pathlib.Path("/work/results/arxiv128")
    meta = {}
    with (work / "a128_tf_mxfp4_ref.meta.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            meta[int(r["sample_idx"])] = r["domain"]

    ref = load_logits_bin(work / "a128_tf_mxfp4_ref.logits.bin")
    arms = ["mxfp4_ref", "iq2xs", "r1_deep_dn", "r2_eq_sh_dn", "r2_eq_sh_up", "r2_full_shallow"]
    out = {"arms": {}, "flip_by_ref_margin_bin": {}}

    for name in arms:
        p = work / f"a128_tf_{name}.logits.bin"
        if not p.exists():
            continue
        lg = load_logits_bin(p)
        margins = []
        by_dom = {"code": [], "ja": [], "en_math": [], "tools_official": []}
        for (s, pos), (_, pairs) in lg.items():
            if len(pairs) >= 2:
                m = float(pairs[0][1] - pairs[1][1])
                margins.append(m)
                by_dom[meta[s]].append(m)
        arr = np.array(margins)
        out["arms"][name] = {
            "n": int(len(arr)),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "frac_lt_0_50_pct": round(float(np.mean(arr < 0.50) * 100), 2),
            "frac_lt_0_10_pct": round(float(np.mean(arr < 0.10) * 100), 2),
            "frac_lt_0_05_pct": round(float(np.mean(arr < 0.05) * 100), 2),
            "frac_lt_0_01_pct": round(float(np.mean(arr < 0.01) * 100), 2),
            "domain_median": {d: round(float(np.median(v)), 4) for d, v in by_dom.items()},
            "domain_frac_lt_0_50_pct": {d: round(float(np.mean(np.array(v) < 0.50) * 100), 2) for d, v in by_dom.items()},
        }

    # Flip rate on IQ2_XS conditioned on MXFP4 z1 - z2 margin!
    iq = load_logits_bin(work / "a128_tf_iq2xs.logits.bin")
    bins = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 100.0)]
    bin_stats = []
    logit_shifts = []
    for k, (lse_r, pr) in ref.items():
        if k not in iq or len(pr) < 2:
            continue
        lse_c, pc = iq[k]
        m_ref = float(pr[0][1] - pr[1][1])
        flipped = pr[0][0] != pc[0][0]
        cmap = dict(pc)
        if pr[0][0] in cmap and pr[1][0] in cmap:
            m_cand_on_refpair = float(cmap[pr[0][0]] - cmap[pr[1][0]])
            logit_shifts.append(abs(m_ref - m_cand_on_refpair))
        for lo, hi in bins:
            if lo <= m_ref < hi:
                bin_stats.append((f"[{lo},{hi})", flipped))
                break

    agg = {}
    for lbl, fl in bin_stats:
        agg.setdefault(lbl, []).append(int(fl))
    out["iq2xs_margin_perturbation_abs_dz12"] = {
        "n_both_in_top20": len(logit_shifts),
        "median_abs_delta_margin": round(float(np.median(logit_shifts)), 4),
        "mean_abs_delta_margin": round(float(np.mean(logit_shifts)), 4),
        "p90_abs_delta_margin": round(float(np.percentile(logit_shifts, 90)), 4),
    }
    for lo, hi in bins:
        lbl = f"[{lo},{hi})"
        vals = agg.get(lbl, [])
        out["flip_by_ref_margin_bin"][lbl] = {
            "n": len(vals),
            "share_pct": round(len(vals) / len(ref) * 100, 2),
            "top1_flip_rate_pct": round(float(np.mean(vals) * 100), 2) if vals else 0.0,
        }

    dst = work / "logit_margin_audit.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

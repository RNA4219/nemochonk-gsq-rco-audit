"""Step 2 analysis: Compare exact per-position Decode Top-10 routing between
MXFP4 reference and IQ2_XS (and optional surgical-restored GGUF).

Reads binary dumps produced by nemochonk_route_probe (.topk.bin, .logits.bin, .meta.tsv)
and/or ml5_capture.py reference NPZ/JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import struct
from collections import defaultdict
import numpy as np

MOE_LAYERS = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]

def load_topk_bin(path: pathlib.Path, phase_filter: int | None = 1):
    """Returns dict[(sample_idx, layer_id, pos)] -> tuple of int expert IDs (len=k)."""
    out = {}
    counts = defaultdict(lambda: np.zeros(512, dtype=np.int64))
    data = path.read_bytes()
    off = 0
    n = len(data)
    while off + 24 <= n:
        s_idx, phase, lid, pos_off, n_tok, k = struct.unpack_from("<6i", data, off)
        off += 24
        cnt = n_tok * k
        ids = np.frombuffer(data, dtype=np.int32, count=cnt, offset=off).reshape(n_tok, k)
        off += cnt * 4
        if phase_filter is not None and phase != phase_filter:
            continue
        for t in range(n_tok):
            row = tuple(int(x) for x in ids[t])
            out[(s_idx, lid, pos_off + t)] = row
            for e in row:
                if 0 <= e < 512:
                    counts[lid][e] += 1
    return out, counts

def load_meta_tsv(path: pathlib.Path):
    meta = {}
    with path.open(encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            meta[int(row["sample_idx"])] = row
    return meta

def load_logits_bin(path: pathlib.Path):
    """Returns dict[(sample_idx, pos)] -> (lse, [(tid, val), ...])."""
    out = {}
    data = path.read_bytes()
    off = 0
    n = len(data)
    while off + 16 <= n:
        s_idx, pos, topn = struct.unpack_from("<3i", data, off)
        lse = struct.unpack_from("<f", data, off + 12)[0]
        off += 16
        pairs = []
        for _ in range(topn):
            tid, val = struct.unpack_from("<if", data, off)
            off += 8
            pairs.append((tid, val))
        out[(s_idx, pos)] = (lse, pairs)
    return out

def avg_ranks(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(vals, dtype=np.float64)
    n = len(vals)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        ranks[order[i:j+1]] = r
        i = j + 1
    return ranks

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = avg_ranks(a), avg_ranks(b)
    ra -= ra.mean(); rb -= rb.mean()
    da, db = np.linalg.norm(ra), np.linalg.norm(rb)
    return float(np.dot(ra, rb) / (da * db)) if da > 0 and db > 0 else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-prefix", required=True, help="MXFP4 probe output prefix")
    ap.add_argument("--cand-prefix", required=True, help="IQ2_XS (or restored) probe output prefix")
    ap.add_argument("--expert-map-json", required=True, help="Original MXFP4 results/expert_map.json")
    ap.add_argument("--layer-csv", required=True, help="Step 1 layer_correspondence.csv")
    ap.add_argument("--phase", type=int, default=1, help="1=decode (default), 0=prefill")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ref_tk, ref_cnt = load_topk_bin(pathlib.Path(args.ref_prefix + ".topk.bin"), args.phase)
    cand_tk, cand_cnt = load_topk_bin(pathlib.Path(args.cand_prefix + ".topk.bin"), args.phase)
    ref_meta = load_meta_tsv(pathlib.Path(args.ref_prefix + ".meta.tsv"))

    # Domain per sample_idx
    dom_by_s = {s: r["domain"] for s, r in ref_meta.items()}

    # Layer-level Top-10 overlap & rank shift
    layer_stats = []
    by_dom_overlap = defaultdict(list)

    # Load original expert_map Decode counts + layer byte sizes (IQ2_XS)
    emap = json.loads(pathlib.Path(args.expert_map_json).read_text(encoding="utf-8"))
    orig_dec = {}
    for g in emap["groups"]:
        if g["scope"] == "phase" and g["phase"] == "decode" and g["domain"] == "all":
            orig_dec = {int(l["layer_id"]): np.array(l["counts"], dtype=np.int64) for l in g["layers"]}
    lrows = list(csv.DictReader(pathlib.Path(args.layer_csv).open(encoding="utf-8")))
    bpe_xs = {int(r["layer_id_gguf_blk"]): int(r["IQ2_XS_bytes_per_expert"]) for r in lrows}
    xs_types = {int(r["layer_id_gguf_blk"]): (r["IQ2_XS_up_type"], r["IQ2_XS_down_type"]) for r in lrows}

    common_keys = sorted(set(ref_tk.keys()) & set(cand_tk.keys()))
    print(f"Common (sample, layer, pos) positions: {len(common_keys)} (ref={len(ref_tk)}, cand={len(cand_tk)})")

    by_layer_keys = defaultdict(list)
    for k in common_keys:
        by_layer_keys[k[1]].append(k)

    for lid in MOE_LAYERS:
        keys = by_layer_keys.get(lid, [])
        if not keys:
            continue
        overlaps = []
        jaccards = []
        exact = 0
        top1_match = 0
        for key in keys:
            a = ref_tk[key]
            b = cand_tk[key]
            sa, sb = set(a), set(b)
            inter = len(sa & sb)
            overlaps.append(inter / 10.0)
            jaccards.append(inter / len(sa | sb))
            if inter == 10:
                exact += 1
            if a[0] == b[0]:
                top1_match += 1
            by_dom_overlap[dom_by_s.get(key[0], "?")].append(inter / 10.0)

        rc = ref_cnt[lid].astype(np.float64)
        cc = cand_cnt[lid].astype(np.float64)
        sp_rc = spearman(rc, cc)
        # Top-64 / Top-256 / Top-317 churn between ref and cand counts
        def top_set(arr, k):
            return set(int(x) for x in np.argsort(-arr, kind="mergesort")[:k])
        t64_ov = len(top_set(rc, 64) & top_set(cc, 64)) / 64.0
        t256_ov = len(top_set(rc, 256) & top_set(cc, 256)) / 256.0
        t317_ov = len(top_set(rc, 317) & top_set(cc, 317)) / 317.0

        # Coverage on CAND (IQ2_XS) using ORIGINAL MXFP4 expert_map.json ranking!
        orig_c = orig_dec[lid]
        total_c = int(cc.sum())
        cov_orig_256 = float(sum(cc[e] for e in top_set(orig_c, 256)) / total_c) if total_c else 0.0
        cov_orig_317 = float(sum(cc[e] for e in top_set(orig_c, 317)) / total_c) if total_c else 0.0
        cov_ref_317 = float(sum(cc[e] for e in top_set(rc, 317)) / total_c) if total_c else 0.0
        cov_cand_317 = float(sum(cc[e] for e in top_set(cc, 317)) / total_c) if total_c else 0.0
        cov_naive_317 = float(cc[:317].sum() / total_c) if total_c else 0.0

        layer_stats.append({
            "layer_id": lid,
            "IQ2_XS_up": xs_types[lid][0],
            "IQ2_XS_down": xs_types[lid][1],
            "positions": len(keys),
            "topk_overlap_recall10": round(float(np.mean(overlaps)), 4),
            "topk_jaccard": round(float(np.mean(jaccards)), 4),
            "topk_exact10_rate": round(exact / len(keys), 4),
            "top1_expert_match": round(top1_match / len(keys), 4),
            "count_spearman_ref_vs_cand": round(sp_rc, 4),
            "top64_set_overlap": round(t64_ov, 4),
            "top256_set_overlap": round(t256_ov, 4),
            "top317_set_overlap": round(t317_ov, 4),
            "cand_cov_naive_k317": round(cov_naive_317 * 100, 2),
            "cand_cov_orig_mxfp4_map_k317": round(cov_orig_317 * 100, 2),
            "cand_cov_same_sample_ref_k317": round(cov_ref_317 * 100, 2),
            "cand_cov_same_sample_cand_k317": round(cov_cand_317 * 100, 2),
        })

    # Global fixed-VRAM budget coverage on CAND (IQ2_XS) Decode visits!
    total_visits = sum(int(cand_cnt[lid].sum()) for lid in MOE_LAYERS)
    sum_bpe = sum(bpe_xs[lid] for lid in MOE_LAYERS)
    vram_cov = []
    for bgib in [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]:
        budget_b = int(bgib * (1024 ** 3))
        k_unif = min(512, budget_b // sum_bpe)
        hit_naive = sum(int(cand_cnt[l][:k_unif].sum()) for l in MOE_LAYERS)
        hit_orig_map = 0
        hit_ref_same = 0
        hit_cand_oracle = 0
        for l in MOE_LAYERS:
            top_orig = np.argsort(-orig_dec[l], kind="mergesort")[:k_unif]
            top_ref = np.argsort(-ref_cnt[l], kind="mergesort")[:k_unif]
            top_cand = np.argsort(-cand_cnt[l], kind="mergesort")[:k_unif]
            hit_orig_map += int(cand_cnt[l][top_orig].sum())
            hit_ref_same += int(cand_cnt[l][top_ref].sum())
            hit_cand_oracle += int(cand_cnt[l][top_cand].sum())
        vram_cov.append({
            "budget_gib": bgib,
            "uniform_k_per_layer": k_unif,
            "cand_cov_naive_id": round(hit_naive / total_visits * 100, 2) if total_visits else 0.0,
            "cand_cov_orig_mxfp4_map": round(hit_orig_map / total_visits * 100, 2) if total_visits else 0.0,
            "cand_cov_same_sample_ref_mxfp4": round(hit_ref_same / total_visits * 100, 2) if total_visits else 0.0,
            "cand_cov_oracle_cand": round(hit_cand_oracle / total_visits * 100, 2) if total_visits else 0.0,
        })

    # Logits top-1 agreement (if .logits.bin exists)
    logit_summary = {}
    rp = pathlib.Path(args.ref_prefix + ".logits.bin")
    cp = pathlib.Path(args.cand_prefix + ".logits.bin")
    if rp.exists() and cp.exists():
        rl = load_logits_bin(rp)
        cl = load_logits_bin(cp)
        ck = sorted(set(rl.keys()) & set(cl.keys()))
        t1_eq = 0
        t1_in_c5 = 0
        by_dom_t1 = defaultdict(list)
        abs_lp_diff = []
        for k in ck:
            lse_r, pr = rl[k]
            lse_c, pc = cl[k]
            if not pr or not pc: continue
            eq = (pr[0][0] == pc[0][0])
            if eq: t1_eq += 1
            if pr[0][0] in {x[0] for x in pc[:5]}: t1_in_c5 += 1
            by_dom_t1[dom_by_s.get(k[0], "?")].append(1.0 if eq else 0.0)
            # Logprob diff on ref's top-1 if present in cand top-n
            cmap = {tid: val - lse_c for tid, val in pc}
            if pr[0][0] in cmap:
                abs_lp_diff.append(abs((pr[0][1] - lse_r) - cmap[pr[0][0]]))
        logit_summary = {
            "positions": len(ck),
            "top1_token_agreement": round(t1_eq / len(ck), 4) if ck else 0.0,
            "ref_top1_in_cand_top5": round(t1_in_c5 / len(ck), 4) if ck else 0.0,
            "mean_abs_ref_top1_logprob_diff": round(float(np.mean(abs_lp_diff)), 4) if abs_lp_diff else None,
            "by_domain_top1_agreement": {d: round(float(np.mean(v)), 4) for d, v in sorted(by_dom_t1.items())},
        }

    report = {
        "ref_prefix": args.ref_prefix,
        "cand_prefix": args.cand_prefix,
        "phase": "decode" if args.phase == 1 else "prefill",
        "common_layer_positions": len(common_keys),
        "total_cand_visits": total_visits,
        "mean_topk_overlap_recall10": round(float(np.mean([r["topk_overlap_recall10"] for r in layer_stats])), 4) if layer_stats else 0.0,
        "mean_count_spearman": round(float(np.mean([r["count_spearman_ref_vs_cand"] for r in layer_stats])), 4) if layer_stats else 0.0,
        "by_domain_topk_overlap": {d: round(float(np.mean(v)), 4) for d, v in sorted(by_dom_overlap.items())},
        "logit_summary": logit_summary,
        "fixed_vram_budget_coverage_on_cand": vram_cov,
        "per_layer": layer_stats,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out_json}")
    print(f"  mean top-10 overlap = {report['mean_topk_overlap_recall10']:.4f}")
    print(f"  mean count Spearman = {report['mean_count_spearman']:.4f}")
    print(f"  by domain overlap   = {report['by_domain_topk_overlap']}")
    print(f"  logits summary      = {logit_summary}")
    for vc in vram_cov:
        print(" ", vc)

if __name__ == "__main__":
    main()

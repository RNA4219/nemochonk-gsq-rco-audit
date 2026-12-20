"""arXiv statistical comparison: exact McNemar two-sided p-value + 10,000-resample
paired bootstrap 95% CIs on accuracy, truncation rate, and mean generation tokens.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random

def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    log_denom = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        lp = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        tail += math.exp(lp)
    return min(1.0, 2.0 * tail)

def paired_bootstrap_ci(diffs: list[float], n_iter: int = 10000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_iter):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return [round(means[int(0.025 * n_iter)], 4), round(means[int(0.975 * n_iter)], 4)]

def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]

def compare(base_recs: dict, cand_recs: dict, label: str, n_iter: int = 10000):
    tids = sorted(set(base_recs) & set(cand_recs))
    acc_diffs = []
    tr_diffs = []
    len_diffs = []
    b = c = 0  # b: base=1 cand=0, c: base=0 cand=1
    for t in tids:
        x = 1.0 if base_recs[t]["correct"] else 0.0
        y = 1.0 if cand_recs[t]["correct"] else 0.0
        acc_diffs.append(y - x)
        if x == 1.0 and y == 0.0: b += 1
        elif x == 0.0 and y == 1.0: c += 1
        tx = 1.0 if base_recs[t]["truncated"] else 0.0
        ty = 1.0 if cand_recs[t]["truncated"] else 0.0
        tr_diffs.append(ty - tx)
        len_diffs.append(float(cand_recs[t]["gen_len"] - base_recs[t]["gen_len"]))
    n = len(tids)
    # Domain breakdown
    by_dom = {}
    for dom in ("ja", "code", "en_math", "tools_official"):
        dt = [t for t in tids if base_recs[t]["domain"] == dom]
        if not dt: continue
        db = sum(1 for t in dt if base_recs[t]["correct"] and not cand_recs[t]["correct"])
        dc = sum(1 for t in dt if (not base_recs[t]["correct"]) and cand_recs[t]["correct"])
        dd = [(1.0 if cand_recs[t]["correct"] else 0.0) - (1.0 if base_recs[t]["correct"] else 0.0) for t in dt]
        by_dom[dom] = {
            "n": len(dt),
            "base_correct": sum(1 for t in dt if base_recs[t]["correct"]),
            "cand_correct": sum(1 for t in dt if cand_recs[t]["correct"]),
            "delta_acc_pt": round(sum(dd) / len(dt) * 100, 2),
            "wins_c_losses_b": [dc, db],
            "mcnemar_p": round(exact_mcnemar_p(db, dc), 5),
        }
    return {
        "comparison": label,
        "n": n,
        "delta_acc_pt": round(sum(acc_diffs) / n * 100, 2),
        "delta_acc_ci95_pt": [round(v * 100, 2) for v in paired_bootstrap_ci(acc_diffs, n_iter)],
        "wins_cand_vs_losses": [c, b],
        "mcnemar_exact_p": round(exact_mcnemar_p(b, c), 5),
        "delta_trunc_pt": round(sum(tr_diffs) / n * 100, 2),
        "delta_trunc_ci95_pt": [round(v * 100, 2) for v in paired_bootstrap_ci(tr_diffs, n_iter)],
        "delta_mean_tokens": round(sum(len_diffs) / n, 2),
        "delta_mean_tokens_ci95": paired_bootstrap_ci(len_diffs, n_iter),
        "by_domain": by_dom,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--prefix", default="a128_")
    ap.add_argument("--arms", required=True, help="Comma-sep arm names, e.g. mxfp4_ref,iq2xs,r1_deep_dn,r2_eq_sh_dn,r2_eq_sh_up,r2_full_shallow")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    sdir = pathlib.Path(args.scores_dir)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    data = {}
    summary = {}
    for a in arms:
        p = sdir / f"{args.prefix}{a}_score.json"
        if not p.exists():
            print(f"SKIP missing {p}")
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        data[a] = {r["task_id"]: r for r in j["records"]}
        n = j["total"]; k = j["correct"]
        summary[a] = {
            "correct": k, "total": n,
            "accuracy_pct": round(k / n * 100, 2),
            "wilson_ci95_pct": [round(v * 100, 2) for v in wilson_ci(k, n)],
            "truncated": j["truncated"],
            "per_domain": j["per_domain"],
        }

    comps = []
    if "mxfp4_ref" in data:
        for a in arms:
            if a != "mxfp4_ref" and a in data:
                comps.append(compare(data["mxfp4_ref"], data[a], f"{a}_vs_mxfp4_ref"))
    if "iq2xs" in data:
        for a in arms:
            if a not in ("mxfp4_ref", "iq2xs") and a in data:
                comps.append(compare(data["iq2xs"], data[a], f"{a}_vs_iq2xs"))

    out = {"summary": summary, "paired_comparisons": comps}
    pathlib.Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out_json}")
    for a, st in summary.items():
        print(f"  {a:18s}: {st['correct']:3d}/{st['total']} ({st['accuracy_pct']:5.2f}%, CI95={st['wilson_ci95_pct']}) trunc={st['truncated']}")
    print("=== Paired Comparisons ===")
    for c in comps:
        print(f"  {c['comparison']:32s}: dAcc={c['delta_acc_pt']:+5.2f}pt CI={c['delta_acc_ci95_pt']} W/L={c['wins_cand_vs_losses']} p={c['mcnemar_exact_p']:.4f} | dTrunc={c['delta_trunc_pt']:+5.2f}pt | dTok={c['delta_mean_tokens']:+6.2f}")

if __name__ == "__main__":
    main()

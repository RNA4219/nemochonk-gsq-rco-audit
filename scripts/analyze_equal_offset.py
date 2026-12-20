"""Equal-downstream-distance (Delta k = +1, +2, +3 MoE blocks) & equal-byte (+1.23 GiB)
routing-recovery and logit-fidelity analyzer across all surgical restoration arms.
"""
from __future__ import annotations

import json
import pathlib

MOE_LAYERS = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]
IDX = {l: i for i, l in enumerate(MOE_LAYERS)}


def load_arm_layers(a128_dir: pathlib.Path, arm: str) -> tuple[dict[int, float], dict]:
    p = a128_dir / f"a128_routing_decode_{arm}.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    per_l = {int(r["layer_id"]): float(r["topk_overlap_recall10"]) * 100.0 for r in j["per_layer"]}
    return per_l, j


def metric_at(base_l: dict[int, float], cand_l: dict[int, float], blk: int) -> dict:
    b = base_l[blk]
    c = cand_l[blk]
    gain = c - b
    gap = max(1e-9, 100.0 - b)
    closure = gain / gap * 100.0
    return {
        "blk": blk,
        "iq2xs_ov_pct": round(b, 2),
        "arm_ov_pct": round(c, 2),
        "gain_pt": round(gain, 2),
        "drift_closed_pct": round(closure, 2),
    }


def main():
    here = pathlib.Path(__file__).resolve().parent
    a128 = here.parent / "outputs" / "arxiv128"
    base_l, base_j = load_arm_layers(a128, "iq2xs")

    arm_Windows = {
        "r2_eq_sh_dn": {"desc": "L3/4/5 down (+1.23 GiB, 3 tensors)", "anchor_last_moe": 5, "offsets": [1, 2, 3]},
        "r2_eq_sh_up": {"desc": "L3/4/5 up (+1.23 GiB, 3 tensors)", "anchor_last_moe": 5, "offsets": [1, 2, 3]},
        "r_mid_dn":    {"desc": "L17/18/19 down (+1.23 GiB, 3 tensors)", "anchor_last_moe": 19, "offsets": [1, 2, 3]},
        "r2_full_shallow": {"desc": "L3/4/5/7 both (+3.28 GiB, 8 tensors)", "anchor_last_moe": 7, "offsets": [1, 2, 3]},
    }

    report = {
        "base_iq2xs_mean_ov_pct": round(base_j["mean_topk_overlap_recall10"] * 100.0, 2),
        "base_iq2xs_abs_dlogp": base_j["logit_summary"]["mean_abs_ref_top1_logprob_diff"],
        "contiguous_window_downstream_offsets": {},
        "dispersed_arms": {},
    }

    for arm, cfg in arm_Windows.items():
        p = a128 / f"a128_routing_decode_{arm}.json"
        if not p.exists():
            continue
        cand_l, cand_j = load_arm_layers(a128, arm)
        a_idx = IDX[cfg["anchor_last_moe"]]
        offs = {}
        for dk in cfg["offsets"]:
            target_blk = MOE_LAYERS[a_idx + dk]
            offs[f"delta_k_+{dk}"] = metric_at(base_l, cand_l, target_blk)
        mean_gain_1_3 = round(sum(v["gain_pt"] for v in offs.values()) / len(offs), 2)
        mean_closure_1_3 = round(sum(v["drift_closed_pct"] for v in offs.values()) / len(offs), 2)
        report["contiguous_window_downstream_offsets"][arm] = {
            "description": cfg["desc"],
            "mean_model_ov_pct": round(cand_j["mean_topk_overlap_recall10"] * 100.0, 2),
            "mean_model_gain_pt": round((cand_j["mean_topk_overlap_recall10"] - base_j["mean_topk_overlap_recall10"]) * 100.0, 2),
            "abs_dlogp": cand_j["logit_summary"]["mean_abs_ref_top1_logprob_diff"],
            "top1_logit_agree": cand_j["logit_summary"]["top1_token_agreement"],
            "downstream_unedited": offs,
            "mean_dk1_to_3_gain_pt": mean_gain_1_3,
            "mean_dk1_to_3_drift_closed_pct": mean_closure_1_3,
        }

    # Dispersed arms: r1_deep_dn (L30, L34, L37 down) and r_rand_3 (L8d, L10d, L18u)
    for arm, probes in [
        ("r1_deep_dn", [("after_L30_+1", 32), ("after_L30_+2", 33), ("after_L34_+1", 36)]),
        ("r_rand_3", [("after_L8d_+1", 9), ("after_L10d_+1", 12), ("after_L18u_+1", 19)]),
    ]:
        p = a128 / f"a128_routing_decode_{arm}.json"
        if not p.exists():
            continue
        cand_l, cand_j = load_arm_layers(a128, arm)
        pts = {lbl: metric_at(base_l, cand_l, blk) for lbl, blk in probes}
        report["dispersed_arms"][arm] = {
            "mean_model_ov_pct": round(cand_j["mean_topk_overlap_recall10"] * 100.0, 2),
            "mean_model_gain_pt": round((cand_j["mean_topk_overlap_recall10"] - base_j["mean_topk_overlap_recall10"]) * 100.0, 2),
            "abs_dlogp": cand_j["logit_summary"]["mean_abs_ref_top1_logprob_diff"],
            "top1_logit_agree": cand_j["logit_summary"]["top1_token_agreement"],
            "local_downstream_probes": pts,
        }

    out_p = a128 / "equal_offset_routing_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

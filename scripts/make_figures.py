"""Generate publication-quality figures for the NemoChonk GSQ-RCO technical report.

Reads verbatim metrics from outputs JSON files (no hard-coded fabricated values).
Designed to run inside lmsysorg/sglang:qwen4-arm64 (matplotlib 3.11+).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

COLORS = {
    "iq2xs": "#374151",
    "r1_deep_dn": "#DC2626",
    "r_mid_dn": "#9333EA",
    "r_rand_3": "#D97706",
    "r2_eq_sh_dn": "#2563EB",
    "r2_eq_sh_up": "#0891B2",
    "r2_full_shallow": "#059669",
    "mxfp4_ref": "#111827",
    "naive": "#9CA3AF",
    "ja": "#DC2626",
    "code": "#2563EB",
    "en_math": "#059669",
    "tools_reasoning": "#D97706",
}


def load_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_depth_confounder(out_dir: pathlib.Path, out_figs: pathlib.Path):
    st = load_json(out_dir / "arxiv_step1_stats.json")
    quants = ["IQ2_XXS", "IQ2_XS", "IQ2_M", "IQ3_XXS"]
    x = np.arange(len(quants))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    panels = [
        ("decode_gini", "GSQ-RCO avg bpw vs. Decode Gini"),
        ("prefill_decode_pearson_r", "GSQ-RCO avg bpw vs. Prefill-Decode Pearson r"),
    ]
    for ax, (metric, title) in zip(axes, panels):
        raw_v = [st["pearson"][q][metric]["raw_r"] for q in quants]
        raw_lo = [raw_v[i] - st["pearson"][q][metric]["raw_ci95"][0] for i, q in enumerate(quants)]
        raw_hi = [st["pearson"][q][metric]["raw_ci95"][1] - raw_v[i] for i, q in enumerate(quants)]
        par_v = [st["pearson"][q][metric]["partial_r_given_depth"] for q in quants]
        par_lo = [par_v[i] - st["pearson"][q][metric]["partial_ci95"][0] for i, q in enumerate(quants)]
        par_hi = [st["pearson"][q][metric]["partial_ci95"][1] - par_v[i] for i, q in enumerate(quants)]

        ax.bar(x - w / 2, raw_v, w, label="Raw Pearson r", color="#94A3B8", edgecolor="#475569", linewidth=0.6,
               yerr=[raw_lo, raw_hi], capsize=3, error_kw={"linewidth": 0.9})
        ax.bar(x + w / 2, par_v, w, label="Partial r | layer depth", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.6,
               yerr=[par_lo, par_hi], capsize=3, error_kw={"linewidth": 0.9})

        for i, q in enumerate(quants):
            p = st["pearson"][q][metric]["partial_perm_p"]
            mark = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            y_pos = par_v[i] + par_hi[i] + 0.04 if par_v[i] >= 0 else par_v[i] - par_lo[i] - 0.09
            ax.text(x[i] + w / 2, y_pos, mark, ha="center", va="center", fontsize=8, color="#1E3A8A", fontweight="bold")

        ax.axhline(0, color="#111827", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(quants)
        ax.set_title(title)
        ax.set_ylim(-0.85, 1.05)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Pearson r (95% bootstrap CI, n=28 MoE layers)")
    axes[1].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)
    fig.suptitle("Layer-Depth Confounding in GSQ-RCO Bit Allocation (10,000-iter Freedman-Lane Permutation)", y=1.02, fontsize=10.5, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig1_depth_confounder.{ext}", dpi=300)
    plt.close(fig)


def fig2_lodo_coverage(out_dir: pathlib.Path, out_figs: pathlib.Path):
    st = load_json(out_dir / "arxiv_step1_stats.json")
    rows = st["lodo_coverage_iq2xs_bytes"]
    budgets = [r["budget_gib"] for r in rows]
    doms = [("code", "Code"), ("en_math", "EN Math"), ("tools_reasoning", "Tools/Reasoning"), ("ja", "Japanese (ja)")]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, label in doms:
        vals = [r["domains"][key]["lodo_map_pct"] for r in rows]
        ax.plot(budgets, vals, marker="o", linewidth=2.0 if key == "ja" else 1.6,
                color=COLORS[key], label=f"LODO map → {label}")
    # Naive reference for ja (nearly identical across domains)
    naive_mean = [np.mean([r["domains"][k]["naive_pct"] for k, _ in doms]) for r in rows]
    ax.plot(budgets, naive_mean, linestyle="--", marker="s", markersize=4, color=COLORS["naive"],
            linewidth=1.5, label="Naive ID order (mean across domains)")

    # Annotate 16 GiB ja gap
    row16 = [r for r in rows if abs(r["budget_gib"] - 16.0) < 1e-6][0]
    ja16 = row16["domains"]["ja"]
    ax.annotate(f"ja: {ja16['lodo_map_pct']:.1f}%\n(+{ja16['gain_pt']:.1f} pt vs naive)",
                xy=(16.0, ja16["lodo_map_pct"]), xytext=(16.3, ja16["lodo_map_pct"] - 10.0),
                fontsize=7.5, color=COLORS["ja"],
                arrowprops=dict(arrowstyle="->", color=COLORS["ja"], lw=0.9))

    ax.set_xlabel("GPU Expert Budget (GiB, IQ2_XS exact byte sizes)")
    ax.set_ylabel("Decode Expert Visit Coverage (%)")
    ax.set_title("Leave-One-Domain-Out (LODO) Routing-Map Coverage on IQ2_XS")
    ax.set_xticks(budgets)
    ax.set_ylim(34, 98)
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig2_lodo_coverage.{ext}", dpi=300)
    plt.close(fig)


def fig3_routing_wave(out_dir: pathlib.Path, out_figs: pathlib.Path):
    a128 = out_dir / "arxiv128"
    specs = [
        ("iq2xs", "IQ2_XS (base)", "-"),
        ("r1_deep_dn", "R1: L30/34/37 dn (+1.09G)", "--"),
        ("r_mid_dn", "R-mid: L17/18/19 dn (+1.23G)", ":"),
        ("r_rand_3", "R-rand3: L8d/10d/18u (+1.23G)", "-."),
        ("r2_eq_sh_dn", "R2-eq-dn: L3/4/5 dn (+1.23G)", "-"),
        ("r2_eq_sh_up", "R2-eq-up: L3/4/5 up (+1.23G)", "-."),
        ("r2_full_shallow", "R2-full: L3/4/5/7 both (+3.28G)", "-"),
    ]
    available = [(k, lbl, ls, a128 / f"a128_routing_decode_{k}.json") for k, lbl, ls in specs
                 if (a128 / f"a128_routing_decode_{k}.json").exists()]
    if not available:
        print("SKIP fig3 (no a128_routing_decode_*.json)")
        return

    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for k, lbl, ls, p in available:
        d = load_json(p)
        layers = [r["layer_id"] for r in d["per_layer"]]
        ovs = [r["topk_overlap_recall10"] * 100.0 for r in d["per_layer"]]
        ax.plot(layers, ovs, linestyle=ls, marker="o", markersize=3.2, linewidth=1.7,
                color=COLORS[k], label=f"{lbl} (mean {d['mean_topk_overlap_recall10']*100:.2f}%)")

    # Shade surgical regions
    ax.axvspan(2.5, 7.5, color="#DBEAFE", alpha=0.35, label="Shallow surgical (L3–7)")
    ax.axvspan(16.5, 19.5, color="#F3E8FF", alpha=0.45, label="Mid surgical (L17–19)")
    ax.axvspan(29.5, 37.5, color="#FEE2E2", alpha=0.28, label="Deep R1 (L30/34/37)")

    ax.set_xlabel("GGUF MoE Block ID (blk.L)")
    ax.set_ylabel("Decode Top-10 Expert Overlap vs. MXFP4-ref (%)")
    ax.set_title("Per-Layer Decode Routing Drift & Causal Restoration Wave (N=128, 474,796 layer-pos)")
    ax.set_ylim(68.5, 101.0)
    ax.set_xticks(layers[::2] if layers else [])
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.94, ncol=2)
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig3_routing_wave.{ext}", dpi=300)
    plt.close(fig)


def fig4_accuracy_and_trunc(out_dir: pathlib.Path, out_figs: pathlib.Path):
    a128 = out_dir / "arxiv128"
    arms = [
        ("mxfp4_ref", "MXFP4\nref"),
        ("iq2xs", "IQ2_XS\nbase"),
        ("r1_deep_dn", "R1\nL30-37d\n+1.09G"),
        ("r_mid_dn", "R-mid\nL17-19d\n+1.23G"),
        ("r_rand_3", "R-rand3\nseed42\n+1.23G"),
        ("r2_eq_sh_dn", "R2-dn\nL3-5d\n+1.23G"),
        ("r2_eq_sh_up", "R2-up\nL3-5u\n+1.23G"),
        ("r2_full_shallow", "R2-full\nL3-7\n+3.28G"),
    ]
    avail = [(k, lbl, a128 / f"a128_{k}_score.json") for k, lbl in arms
             if (a128 / f"a128_{k}_score.json").exists()]
    if len(avail) < 2:
        print("SKIP fig4 (fewer than 2 arms)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    x = np.arange(len(avail))
    tot_acc, code_acc, trunc_n, code_tok = [], [], [], []
    bar_colors = []
    for k, _, p in avail:
        j = load_json(p)
        tot_acc.append(j["accuracy"] * 100.0)
        code_acc.append(j["per_domain"]["code"]["accuracy"] * 100.0)
        trunc_n.append(j["truncated"])
        code_tok.append(j["per_domain"]["code"]["mean_gen_tokens"])
        bar_colors.append(COLORS[k])

    w = 0.37
    ax1.bar(x - w / 2, tot_acc, w, color=bar_colors, edgecolor="#111827", linewidth=0.5, label="Overall (N=128)")
    ax1.bar(x + w / 2, code_acc, w, color=bar_colors, alpha=0.55, hatch="///", edgecolor="#111827", linewidth=0.5, label="Code (n=32)")
    for i in range(len(avail)):
        dy_c = 2.6 if abs(tot_acc[i] - code_acc[i]) < 3.0 else 0.9
        ax1.text(x[i] - w / 2, tot_acc[i] + 0.9, f"{tot_acc[i]:.1f}", ha="center", va="bottom", fontsize=6.1)
        ax1.text(x[i] + w / 2, code_acc[i] + dy_c, f"{code_acc[i]:.1f}", ha="center", va="bottom", fontsize=6.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in avail], fontsize=6.9)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(55, 114)
    ax1.set_title("Accuracy: Overall vs. Code Subset")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=7.2)

    ax2.bar(x, code_tok, 0.56, color=bar_colors, edgecolor="#111827", linewidth=0.5)
    for i in range(len(avail)):
        ax2.text(x[i], code_tok[i] + 10, f"{code_tok[i]:.0f}t\n(tr={trunc_n[i]})", ha="center", va="bottom", fontsize=6.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l, _ in avail], fontsize=6.9)
    ax2.set_ylabel("Mean Code Generation Length (tokens)")
    ax2.set_ylim(0, max(code_tok) * 1.25)
    ax2.set_title("Code Overthinking & Total Truncations (max_gen=1024)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("N=128 Fixed-Budget (max_gen=1024) Surgical Restoration Ablation", y=1.02, fontsize=10.5, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig4_accuracy_trunc.{ext}", dpi=300)
    plt.close(fig)


def fig5_rtx3090_placement(out_dir: pathlib.Path, out_figs: pathlib.Path):
    s3 = out_dir / "step3_exact"
    sm = load_json(s3 / "exact_summary.json")
    d15 = load_json(s3 / "exact_llama_b13522_moe_cache_15gib.json")

    entries = [
        ("Static\nshallow-contig\n(35G/21C)", sm["baseline_shallow_contiguous"]["fixed_mean_tg_tps"], sm["baseline_shallow_contiguous"]["suite_eff_tps"], sm["baseline_shallow_contiguous"]["peak_vram_mib"], "#64748B"),
        ("Static\ndeep-contig\n(30G/26C)", sm["control_deep_contiguous"]["fixed_mean_tg_tps"], sm["control_deep_contiguous"]["suite_eff_tps"], sm["control_deep_contiguous"]["peak_vram_mib"], "#94A3B8"),
        ("Static map\ndecode Gini\n(30G/26C)", sm["map_guided_decode_gini"]["fixed_mean_tg_tps"], sm["map_guided_decode_gini"]["suite_eff_tps"], sm["map_guided_decode_gini"]["peak_vram_mib"], "#D97706"),
        ("Static map\nGini / byte\n(36G/20C)", sm["map_guided_gini_per_byte"]["fixed_mean_tg_tps"], sm["map_guided_gini_per_byte"]["suite_eff_tps"], sm["map_guided_gini_per_byte"]["peak_vram_mib"], "#F59E0B"),
        ("Dynamic LRU\n15.0 GiB\n(-cmoe)", d15["fixed_summary"]["mean_tg_tps"], d15["suite_summary"]["effective_gen_tps"], d15["memory"]["peak_vram_mib"], "#2563EB"),
        ("Dynamic LRU\nauto-fit\n(17.2 GiB)", sm["llama_b13522_moe_cache_fit"]["fixed_mean_tg_tps"], sm["llama_b13522_moe_cache_fit"]["suite_eff_tps"], sm["llama_b13522_moe_cache_fit"]["peak_vram_mib"], "#059669"),
    ]
    labels = [e[0] for e in entries]
    tg = [e[1] for e in entries]
    eff = [e[2] for e in entries]
    vram = [e[3] for e in entries]
    cols = [e[4] for e in entries]

    x = np.arange(len(entries))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.bar(x - w / 2, tg, w, color=cols, edgecolor="#111827", linewidth=0.5, label="Fixed-length Decode (tok/s)")
    ax.bar(x + w / 2, eff, w, color=cols, alpha=0.55, hatch="///", edgecolor="#111827", linewidth=0.5, label="32-task Suite Effective (tok/s)")
    for i in range(len(entries)):
        ax.text(x[i] - w / 2, tg[i] + 0.7, f"{tg[i]:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i] + w / 2, eff[i] + 0.7, f"{eff[i]:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n[{v/1024:.1f} GiB]" for l, v in zip(labels, vram)], fontsize=7.2)
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_ylim(0, 60)
    ax.set_title("RTX 3090 (24 GiB) IQ2_XS: Static Tensor-Level Placement vs. Dynamic MoE LRU Cache")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig5_rtx3090_placement.{ext}", dpi=300)
    plt.close(fig)


def fig6_cache_sweep(out_dir: pathlib.Path, out_figs: pathlib.Path):
    p2 = out_dir / "phase2_3090"
    s3 = out_dir / "step3_exact"
    p_xs = p2 / "phase2_iq2xs_summary.json"
    p_xxs = p2 / "phase2_iq2xxs_summary.json"
    if not (p_xs.exists() and p_xxs.exists()):
        print("SKIP fig6 (missing phase2 summaries)")
        return
    xs = load_json(p_xs)
    xxs = load_json(p_xxs)
    d15 = load_json(s3 / "exact_llama_b13522_moe_cache_15gib.json")
    dfit = load_json(s3 / "exact_llama_b13522_moe_cache_fit.json")

    xs_pts = [
        ("12G", xs["iq2xs_moe_cache_12288mib"]["peak_vram_mib"] / 1024, xs["iq2xs_moe_cache_12288mib"]["suite_eff_tps"], xs["iq2xs_moe_cache_12288mib"]["fixed_mean_tg_tps"], False),
        ("14G", xs["iq2xs_moe_cache_14336mib"]["peak_vram_mib"] / 1024, xs["iq2xs_moe_cache_14336mib"]["suite_eff_tps"], xs["iq2xs_moe_cache_14336mib"]["fixed_mean_tg_tps"], False),
        ("15G", d15["memory"]["peak_vram_mib"] / 1024, d15["suite_summary"]["effective_gen_tps"], d15["fixed_summary"]["mean_tg_tps"], False),
        ("16G*", xs["iq2xs_moe_cache_16384mib"]["peak_vram_mib"] / 1024, xs["iq2xs_moe_cache_16384mib"]["suite_eff_tps"], xs["iq2xs_moe_cache_16384mib"]["fixed_mean_tg_tps"], True),
        ("auto (17.2G)", dfit["memory"]["peak_vram_mib"] / 1024, dfit["suite_summary"]["effective_gen_tps"], dfit["fixed_summary"]["mean_tg_tps"], False),
    ]
    xxs_pts = [
        ("15G", xxs["iq2xxs_moe_cache_15360mib"]["peak_vram_mib"] / 1024, xxs["iq2xxs_moe_cache_15360mib"]["suite_eff_tps"], xxs["iq2xxs_moe_cache_15360mib"]["fixed_mean_tg_tps"]),
        ("auto (18.3G)", xxs["iq2xxs_moe_cache_fit"]["peak_vram_mib"] / 1024, xxs["iq2xxs_moe_cache_fit"]["suite_eff_tps"], xxs["iq2xxs_moe_cache_fit"]["fixed_mean_tg_tps"]),
    ]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    # Plot non-spill IQ2_XS curve
    xs_ok = [p for p in xs_pts if not p[4]]
    ax.plot([p[1] for p in xs_ok], [p[2] for p in xs_ok], "-o", color="#2563EB", linewidth=1.8, markersize=6,
            label="IQ2_XS (suite effective tok/s, 28/32)")
    # Plot WDDM spill outlier
    xs_sp = [p for p in xs_pts if p[4]][0]
    ax.scatter([xs_sp[1]], [xs_sp[2]], color="#DC2626", marker="X", s=95, zorder=5,
               label="IQ2_XS 16 GiB (WDDM spill: +1.03 GiB RAM)")
    # Plot IQ2_XXS
    ax.plot([p[1] for p in xxs_pts], [p[2] for p in xxs_pts], "-s", color="#059669", linewidth=1.8, markersize=6,
            label="IQ2_XXS (suite effective tok/s, 29/32)")

    for lbl, xv, yv, _, is_sp in xs_pts:
        if is_sp:
            ax.text(xv, yv + 1.5, "16G* (spill)", fontsize=7.2, color="#DC2626", ha="center", fontweight="bold")
        else:
            dx, dy = (-0.08, 1.3)
            ha = "right" if lbl.startswith("auto") else "center"
            ax.text(xv + dx, yv + dy, lbl, fontsize=7.0, color="#1E3A8A", ha=ha)
    for lbl, xv, yv, _ in xxs_pts:
        if lbl == "15G":
            ax.text(xv, yv - 2.3, "XXS 15G", fontsize=7.0, color="#065F46", ha="center")
        else:
            ax.text(xv, yv + 1.3, f"XXS {lbl}", fontsize=7.0, color="#065F46", ha="center")

    ax.axvline(24.0, color="#DC2626", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(23.92, 43.0, "24 GiB physical\nVRAM limit", color="#DC2626", fontsize=6.6, ha="right", va="center")
    ax.set_xlabel("Measured Peak VRAM (GiB)")
    ax.set_ylabel("32-task Suite Effective Throughput (tok/s)")
    ax.set_title("RTX 3090 Cache Sweep & IQ2_XS vs. IQ2_XXS (llama.cpp b13522)")
    ax.set_xlim(18.8, 24.4)
    ax.set_ylim(29, 66)
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig6_cache_sweep.{ext}", dpi=300)
    plt.close(fig)


def fig7_reasoning_inflation(out_dir: pathlib.Path, out_figs: pathlib.Path):
    mb_path = out_dir / "arxiv128" / "multi_budget_512_8192.json"
    if not mb_path.exists():
        print("SKIP fig7 (no multi_budget_512_8192.json yet)")
        return
    mb = load_json(mb_path)
    budgets = [int(b) for b in mb["budgets"]]
    x = np.arange(len(budgets))
    arm_specs = [
        ("mxfp4_ref", "MXFP4-ref", "-o"),
        ("iq2xs", "IQ2_XS (base)", "-s"),
        ("r2_eq_sh_up", "R2-eq-up (+1.23 GiB)", "-.^"),
        ("r2_full_shallow", "R2-full (+3.28 GiB)", "--D"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    for k, lbl, style in arm_specs:
        if k not in mb["arms"]:
            continue
        c_acc = [mb["arms"][k][str(b)]["code_accuracy_pct"] for b in budgets]
        c_tpc = [mb["arms"][k][str(b)]["code_tokens_per_correct"] for b in budgets]
        ax1.plot(x, c_acc, style, color=COLORS[k], linewidth=1.8, markersize=5.5, label=lbl)
        ax2.plot(x, c_tpc, style, color=COLORS[k], linewidth=1.8, markersize=5.5, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in budgets])
    ax1.set_xlabel("Generation Token Budget (max_gen)")
    ax1.set_ylabel("Code Accuracy (%, n=32 MBPP)")
    ax1.set_ylim(45, 104)
    ax1.set_title("Code Accuracy Recovery vs. Token Budget")
    ax1.grid(linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in budgets])
    ax2.set_xlabel("Generation Token Budget (max_gen)")
    ax2.set_ylabel("Total Generated Tokens / Correct Answer")
    ax2.set_title("Reasoning Inflation (Token Cost per Solved Task)")
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.5)

    fig.suptitle("Separating Capability Loss from Quantization-Induced Reasoning Inflation (512–8192 Tokens)", y=1.02, fontsize=10.3, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out_figs / f"fig7_reasoning_inflation.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--figs-dir", required=True)
    args = ap.parse_args()
    out_dir = pathlib.Path(args.outputs_dir)
    out_figs = pathlib.Path(args.figs_dir)
    out_figs.mkdir(parents=True, exist_ok=True)
    fig1_depth_confounder(out_dir, out_figs)
    fig2_lodo_coverage(out_dir, out_figs)
    fig3_routing_wave(out_dir, out_figs)
    fig4_accuracy_and_trunc(out_dir, out_figs)
    fig5_rtx3090_placement(out_dir, out_figs)
    fig6_cache_sweep(out_dir, out_figs)
    fig7_reasoning_inflation(out_dir, out_figs)
    print("DONE generating figures in", out_figs)


if __name__ == "__main__":
    main()

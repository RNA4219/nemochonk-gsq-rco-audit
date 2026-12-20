r"""Phase 2 RTX 3090 --moe-cache-mib sweep harness.

Reuses step3_run_exact.run_one() for exact apples-to-apples parity (official mistral_common v15
token IDs, /completion, fixed-length 128-tok speed vs 32-task completion, verified residency).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step3_run_exact as s3e  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="e.g. iq2xs or iq2xxs")
    ap.add_argument("--caches", required=True, help="Comma-sep MiB values or 'fit', e.g. 12288,14336,16384")
    ap.add_argument("--cpu-share", default="0.00")
    ap.add_argument("--prompts-tsv", default=str(HERE / "step2_prompts_32.tsv"))
    ap.add_argument("--llama-server", default=r"<LOCAL_PATH>")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = s3e.load_prompts_tsv(pathlib.Path(args.prompts_tsv))

    summary_path = out_dir / f"phase2_{args.tag}_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    for item in [x.strip() for x in args.caches.split(",") if x.strip()]:
        if item == "fit":
            name = f"{args.tag}_moe_cache_fit"
            extra = ["--moe-cache-fit"]
        else:
            mib = int(item)
            name = f"{args.tag}_moe_cache_{mib}mib"
            extra = ["-cmoe", "--moe-cache-mib", str(mib), "--moe-cache-cpu-share", str(args.cpu_share)]
        try:
            r = s3e.run_one(name, args.llama_server, args.model, extra, prompts, out_dir)
            summary[name] = {
                "cache_arg": item,
                "load_s": r["load_s"],
                "cuda0_model_mib": r["residency"]["cuda0_model_mib"],
                "cpu_mapped_sum_mib": r["residency"]["cpu_mapped_sum_mib"],
                "moe_cache_lines": r["residency"]["moe_cache_lines"],
                "peak_vram_mib": r["memory"]["peak_vram_mib"],
                "peak_ram_mb": r["memory"]["peak_ram_mb"],
                "fixed_mean_ttft_s": r["fixed_summary"]["mean_ttft_s"],
                "fixed_mean_pp_tps": r["fixed_summary"]["mean_pp_tps"],
                "fixed_mean_tg_tps": r["fixed_summary"]["mean_tg_tps"],
                "suite_wall_s": r["suite_summary"]["total_wall_s"],
                "suite_gen_tokens": r["suite_summary"]["total_gen_tokens"],
                "suite_eff_tps": r["suite_summary"]["effective_gen_tps"],
            }
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            summary[name] = {"error": str(e)}
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== PHASE 2 SUMMARY ({args.tag}) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

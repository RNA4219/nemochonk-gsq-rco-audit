r"""RTX 3090 Runtime Bit-Invariance Suite on IQ2_XS (llama.cpp b13522, FlashAttention).

Tests whether pure-CUDA (-cmoe) greedy trajectories (temp=0, seed=42, exact official v15 prompt_ids,
32 tasks) remain bit-invariant or bifurcate under the 3 practical serving perturbations:
  1. chunk_ub128       : Prefill batch/ubatch chunk split changed from 512 -> 128 (cold cache, np=1)
  2. warm_prefix_cache : Prefix KV cache warmed with first half of prompt (cache_prompt=True, np=1, ub=512)
  3. concurrent_np4    : 4 parallel slots (-np 4, -c 16384, cache 14336 MiB) with 4 concurrent threads
Compared against canonical cold_single_ub512 (exact_llama_b13522_moe_cache_15gib.meta.tsv, 6,020 tokens,
already verified 32/32 bit-identical to 14336 MiB single-slot!).
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step3"))
import step3_run_exact as s3e  # noqa: E402


def completion_once(port: int, prompt_ids: list[int], n_predict: int, cache_prompt: bool = False, slot_id: int = -1) -> list[int]:
    body = {
        "prompt": prompt_ids,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": False,
        "cache_prompt": cache_prompt,
        "stream": True,
        "return_tokens": True,
    }
    if slot_id >= 0:
        body["id_slot"] = slot_id
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    tokens = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            evt = json.loads(payload)
            toks = evt.get("tokens") or []
            if toks:
                tokens.extend(int(x) for x in toks)
    return tokens


def compare_trajs(ref: dict[str, list[int]], cand: dict[str, list[int]]) -> dict:
    exact = 0
    first_divs = []
    by_dom_exact = {}
    for tid, a in ref.items():
        b = cand[tid]
        dom = tid.split("-")[0]
        by_dom_exact.setdefault(dom, [0, 0])
        by_dom_exact[dom][1] += 1
        if a == b:
            exact += 1
            by_dom_exact[dom][0] += 1
        else:
            idx = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            first_divs.append({"task_id": tid, "div_token_idx": idx, "ref_len": len(a), "cand_len": len(b)})
    divs = sorted(d["div_token_idx"] for d in first_divs)
    return {
        "n_tasks": len(ref),
        "bit_exact_matches": exact,
        "bit_exact_rate_pct": round(exact / len(ref) * 100, 2),
        "total_tokens": sum(len(v) for v in cand.values()),
        "ref_total_tokens": sum(len(v) for v in ref.values()),
        "median_first_div_token": divs[len(divs) // 2] if divs else None,
        "min_first_div_token": divs[0] if divs else None,
        "by_domain_exact": {d: f"{v[0]}/{v[1]}" for d, v in sorted(by_dom_exact.items())},
        "diverged_tasks": first_divs,
    }


def save_meta(out_path: pathlib.Path, prompts: list[dict], cand: dict[str, list[int]]):
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sample_idx", "task_id", "domain", "prompt_len", "gen_len", "gen_ids"])
        for i, p in enumerate(prompts):
            toks = cand[p["task_id"]]
            w.writerow([i, p["task_id"], p["domain"], len(p["prompt_ids"]), len(toks), ",".join(map(str, toks))])


def run_condition(name: str, server_bin: str, model: str, args_list: list[str], prompts: list[dict], mode: str, out_dir: pathlib.Path) -> dict[str, list[int]]:
    port = s3e.free_port()
    log_p = out_dir / f"inv_{name}.log"
    cmd = [
        server_bin, "-m", model, "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--load-mode", "mmap", "--host", "127.0.0.1", "--port", str(port), "-lv", "4",
        "-t", "8", "-tb", "12",
    ] + args_list
    print(f"\n=== [INVARIANCE: {name}] port={port} ===", flush=True)
    log_f = log_p.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    try:
        if not s3e.wait_health(port, timeout_s=300):
            raise RuntimeError(f"{name} failed health check")
        _ = completion_once(port, prompts[0]["prompt_ids"][:32], n_predict=4, cache_prompt=False)

        cand = {}
        t0 = time.monotonic()
        if mode == "cold_single":
            for p in prompts:
                cand[p["task_id"]] = completion_once(port, p["prompt_ids"], n_predict=512, cache_prompt=False)
        elif mode == "warm_prefix":
            for p in prompts:
                pids = p["prompt_ids"]
                half = max(16, len(pids) // 2)
                # Prime slot 0 KV cache with first half of prompt!
                _ = completion_once(port, pids[:half], n_predict=1, cache_prompt=True, slot_id=0)
                # Now decode full prompt hitting warm prefix split at `half`!
                cand[p["task_id"]] = completion_once(port, pids, n_predict=512, cache_prompt=True, slot_id=0)
        elif mode == "concurrent_np4":
            def work(idx_p):
                idx, p = idx_p
                return p["task_id"], completion_once(port, p["prompt_ids"], n_predict=512, cache_prompt=False, slot_id=idx % 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for tid, toks in ex.map(work, enumerate(prompts)):
                    cand[tid] = toks
        print(f"  completed {name} in {time.monotonic() - t0:.1f}s", flush=True)
        save_meta(out_dir / f"inv_{name}.meta.tsv", prompts, cand)
        return cand
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


def main():
    scratch = HERE.parent
    server_bin = r"<LOCAL_PATH>"
    model = r"<LOCAL_PATH>"
    prompts = s3e.load_prompts_tsv(scratch / "step3" / "step2_prompts_32.tsv")
    out_dir = scratch / "outputs" / "invariance_3090"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load canonical cold_single_ub512 reference (15360 MiB; already verified 32/32 identical to 14336 MiB!)
    ref = {}
    with (scratch / "outputs" / "step3_exact" / "exact_llama_b13522_moe_cache_15gib.meta.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ref[r["task_id"]] = [int(x) for x in r["gen_ids"].split(",") if x and x != "-"]

    specs = [
        ("chunk_ub128",       ["-c", "4096", "-np", "1", "-b", "128", "-ub", "128", "-cmoe", "--moe-cache-mib", "15360", "--moe-cache-cpu-share", "0.00"], "cold_single"),
        ("warm_prefix_cache", ["-c", "4096", "-np", "1", "-b", "512", "-ub", "512", "-cmoe", "--moe-cache-mib", "15360", "--moe-cache-cpu-share", "0.00"], "warm_prefix"),
        ("concurrent_np4",    ["-c", "16384", "-np", "4", "-b", "512", "-ub", "512", "-cmoe", "--moe-cache-mib", "14336", "--moe-cache-cpu-share", "0.00"], "concurrent_np4"),
    ]

    summary = {}
    for name, args_list, mode in specs:
        cand = run_condition(name, server_bin, model, args_list, prompts, mode, out_dir)
        cmp = compare_trajs(ref, cand)
        summary[name] = cmp
        print(f"  [{name}] bit-exact={cmp['bit_exact_matches']}/32 ({cmp['bit_exact_rate_pct']}%) "
              f"median_div={cmp['median_first_div_token']} min_div={cmp['min_first_div_token']} "
              f"tok={cmp['total_tokens']} by_dom={cmp['by_domain_exact']}", flush=True)

    # Also include already-measured static -ot CPU/CUDA heterogeneity and cache-size invariance for complete table!
    for s_name in ["baseline_shallow_contiguous", "control_deep_contiguous", "map_guided_decode_gini", "map_guided_gini_per_byte"]:
        m = {}
        with (scratch / "outputs" / "step3_exact" / f"exact_{s_name}.meta.tsv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                m[r["task_id"]] = [int(x) for x in r["gen_ids"].split(",") if x and x != "-"]
        summary[f"heterogeneous_cpu_cuda_{s_name}"] = compare_trajs(ref, m)

    out_json = out_dir / "rtx3090_invariance_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWROTE {out_json}")


if __name__ == "__main__":
    main()

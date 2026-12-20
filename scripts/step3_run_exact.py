r"""Step 3 RTX 3090 exact placement suite using /completion with official mistral_common v15
token IDs from step2_prompts_32.tsv (zero chat-template drift, exact parity with Step 2!).

Separates:
  1. Fixed-length speed benchmark (3 prompts, n_predict=128, ignore_eos=True, cache_prompt=False)
  2. End-to-end task completion benchmark (exact 32 tasks, n_predict=512, ignore_eos=False, cache_prompt=False)

Verifies actual residency from llama-server -lv 4 logs (CPU_Mapped MiB sum & CUDA0 model buffer MiB),
samples peak VRAM (nvidia-smi) & peak RAM (working set), saves exact token IDs for Step 2 scorer parity.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import socket
import subprocess
import threading
import time
import urllib.request

def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def parse_residency_exact(log_text: str) -> dict:
    cpu_mapped = [float(x) for x in re.findall(r"CPU_Mapped model buffer size =\s*([\d.]+) MiB", log_text)]
    cpu_other = [float(x) for x in re.findall(r"load_tensor<LOCAL_PATH> model buffer size =\s*([\d.]+) MiB", log_text)]
    cuda_buf = re.findall(r"CUDA0 model buffer size =\s*([\d.]+) MiB", log_text)
    kv_buf = re.findall(r"CUDA0 KV buffer size =\s*([\d.]+) MiB", log_text)
    comp_buf = re.findall(r"CUDA0 compute buffer size =\s*([\d.]+) MiB", log_text)
    moe_lines = [l.strip() for l in log_text.splitlines() if "moe" in l.lower() and ("cache" in l.lower() or "mib" in l.lower() or "share" in l.lower() or "cpu" in l.lower() or "expert" in l.lower())]
    return {
        "cpu_mapped_count": len(cpu_mapped),
        "cpu_mapped_sum_mib": round(sum(cpu_mapped), 2),
        "cpu_mapped_sizes_mib": cpu_mapped,
        "cpu_other_sum_mib": round(sum(cpu_other), 2),
        "cuda0_model_mib": float(cuda_buf[-1]) if cuda_buf else None,
        "cuda0_kv_mib": round(sum(float(x) for x in kv_buf), 2) if kv_buf else None,
        "cuda0_compute_mib": float(comp_buf[-1]) if comp_buf else None,
        "moe_cache_lines": moe_lines[:20],
    }

class MemSampler:
    def __init__(self, pid: int, interval: float = 0.25):
        self.pid = pid
        self.interval = interval
        self.stop = threading.Event()
        self.peak_vram_mib = 0
        self.peak_ram_mb = 0.0
        self.samples = 0
        self.t = threading.Thread(target=self._loop, daemon=True)

    def start(self): self.t.start()
    def finish(self):
        self.stop.set()
        self.t.join(timeout=3)
        return {"peak_vram_mib": self.peak_vram_mib, "peak_ram_mb": round(self.peak_ram_mb, 1), "samples": self.samples}

    def _loop(self):
        while not self.stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=3,
                ).strip()
                v = int(out.splitlines()[0].strip())
                if v > self.peak_vram_mib: self.peak_vram_mib = v
            except Exception:
                pass
            try:
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {self.pid} -ErrorAction SilentlyContinue).WorkingSet64"],
                    text=True, timeout=3,
                ).strip()
                if out.isdigit():
                    mb = int(out) / (1024 ** 2)
                    if mb > self.peak_ram_mb: self.peak_ram_mb = mb
            except Exception:
                pass
            self.samples += 1
            time.sleep(self.interval)

def wait_health(port: int, timeout_s: int = 300) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False

def completion_stream(port: int, prompt_ids: list[int], n_predict: int, ignore_eos: bool = False):
    body = {
        "prompt": prompt_ids,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": ignore_eos,
        "cache_prompt": False,
        "stream": True,
        "return_tokens": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    tokens = []
    text_parts = []
    timings = {}
    stopped_eos = False
    stopped_limit = False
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
            c = evt.get("content") or ""
            if (toks or c) and ttft is None:
                ttft = time.monotonic() - t0
            if toks:
                tokens.extend(int(x) for x in toks)
            if c:
                text_parts.append(c)
            if evt.get("stop"):
                timings = evt.get("timings") or {}
                stopped_eos = bool(evt.get("stopped_eos"))
                stopped_limit = bool(evt.get("stopped_limit"))
    wall = time.monotonic() - t0
    return {
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "wall_s": round(wall, 4),
        "n_tokens": len(tokens),
        "stopped_eos": stopped_eos,
        "stopped_limit": stopped_limit,
        "tokens": tokens,
        "content": "".join(text_parts),
        "timings": timings,
    }

def load_prompts_tsv(path: pathlib.Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        tid, dom, pids, _ = line.split("\t")
        out.append({"task_id": tid, "domain": dom, "prompt_ids": [int(x) for x in pids.split(",")]})
    return out

def run_one(name: str, server_bin: str, model: str, extra_args: list[str], prompts: list[dict], out_dir: pathlib.Path, n_ctx: int = 4096) -> dict:
    port = free_port()
    log_path = out_dir / f"exact_{name}.log"
    cmd = [
        server_bin,
        "-m", model,
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", str(n_ctx),
        "-np", "1",
        "-b", "512",
        "-ub", "512",
        "-t", "8",
        "-tb", "12",
        "--load-mode", "mmap",
        "--metrics",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", "4",
    ] + extra_args
    print(f"\n=== [{name}] port={port} bin={pathlib.Path(server_bin).parent.parent.name} ===", flush=True)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    t_load0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    sampler = MemSampler(proc.pid, interval=0.25)
    sampler.start()
    try:
        if not wait_health(port, timeout_s=360):
            raise RuntimeError(f"{name} failed to become healthy; see {log_path}")
        load_s = round(time.monotonic() - t_load0, 2)
        print(f"  loaded in {load_s}s", flush=True)

        # Warmup (short, discard)
        _ = completion_stream(port, prompts[0]["prompt_ids"][:32], n_predict=8, ignore_eos=True)

        # 1. Fixed-length speed benchmark (ja-0, code-0, tools-0, exact n_predict=128, ignore_eos=True)
        fixed_ids = [
            next(p for p in prompts if p["domain"] == "ja"),
            next(p for p in prompts if p["domain"] == "code"),
            next(p for p in prompts if p["domain"] == "tools_official"),
        ]
        fixed_res = []
        for p in fixed_ids:
            r = completion_stream(port, p["prompt_ids"], n_predict=128, ignore_eos=True)
            r["task_id"] = p["task_id"]
            r["domain"] = p["domain"]
            r.pop("tokens", None)
            fixed_res.append(r)
            print(f"  [fixed] {p['task_id']:20s}: ttft={r['ttft_s']}s wall={r['wall_s']}s "
                  f"pp={r['timings'].get('prompt_per_second',0):.2f} tg={r['timings'].get('predicted_per_second',0):.2f} t/s", flush=True)

        # 2. End-to-end 32-task completion benchmark (exact v15 IDs, n_predict=512, real EOS)
        task_res = []
        t_suite0 = time.monotonic()
        for p in prompts:
            r = completion_stream(port, p["prompt_ids"], n_predict=512, ignore_eos=False)
            r["task_id"] = p["task_id"]
            r["domain"] = p["domain"]
            r["prompt_len"] = len(p["prompt_ids"])
            task_res.append(r)
        suite_wall = round(time.monotonic() - t_suite0, 3)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        mem = sampler.finish()
        log_f.close()

    residency = parse_residency_exact(log_path.read_text(encoding="utf-8", errors="replace"))
    # Write meta.tsv compatible with score_step2_outputs.py!
    meta_tsv = out_dir / f"exact_{name}.meta.tsv"
    with meta_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sample_idx", "task_id", "domain", "prompt_len", "gen_len", "gen_ids"])
        for i, r in enumerate(task_res):
            w.writerow([i, r["task_id"], r["domain"], r["prompt_len"], len(r["tokens"]), ",".join(map(str, r["tokens"]))])

    tot_tok = sum(r["n_tokens"] for r in task_res)
    mean_pp = sum(r["timings"].get("prompt_per_second", 0) for r in fixed_res) / len(fixed_res)
    mean_tg = sum(r["timings"].get("predicted_per_second", 0) for r in fixed_res) / len(fixed_res)
    mean_ttft = sum(r["ttft_s"] or 0 for r in fixed_res) / len(fixed_res)
    out = {
        "name": name,
        "server_bin": server_bin,
        "model": model,
        "cmd": cmd,
        "load_s": load_s,
        "memory": mem,
        "residency": residency,
        "fixed_summary": {
            "mean_ttft_s": round(mean_ttft, 4),
            "mean_pp_tps": round(mean_pp, 2),
            "mean_tg_tps": round(mean_tg, 2),
        },
        "fixed_results": fixed_res,
        "suite_summary": {
            "n_tasks": len(task_res),
            "total_wall_s": suite_wall,
            "total_gen_tokens": tot_tok,
            "effective_gen_tps": round(tot_tok / suite_wall, 2) if suite_wall > 0 else 0.0,
            "meta_tsv": str(meta_tsv),
        },
        "task_results": [{k: v for k, v in r.items() if k != "tokens"} for r in task_res],
        "granularity_note": "Tensor-level -ot or dynamic --moe-cache-fit; static per-expert pinning UNMEASURED on IQ2_XS",
    }
    res_p = out_dir / f"exact_{name}.json"
    res_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [DONE {name}] load={load_s}s cuda={residency['cuda0_model_mib']}MiB cpu_map={residency['cpu_mapped_sum_mib']}MiB "
          f"vram_pk={mem['peak_vram_mib']}MiB ram_pk={mem['peak_ram_mb']}MB "
          f"fixed_tg={mean_tg:.2f}t/s fixed_pp={mean_pp:.2f}t/s suite={suite_wall:.1f}s ({tot_tok} tok)", flush=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--prompts-tsv", required=True)
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--chonk-server", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts_tsv(pathlib.Path(args.prompts_tsv))
    cfg_data = json.loads(pathlib.Path(args.configs).read_text(encoding="utf-8"))["configs"]
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    plan = [
        ("baseline_shallow_contiguous", args.llama_server, ["-ngl", "99", "-fit", "off", "-ot", f"{cfg_data['baseline_shallow_contiguous']['cpu_ot_regex']}=CPU"]),
        ("control_deep_contiguous",     args.llama_server, ["-ngl", "99", "-fit", "off", "-ot", f"{cfg_data['control_deep_contiguous']['cpu_ot_regex']}=CPU"]),
        ("map_guided_decode_gini",      args.llama_server, ["-ngl", "99", "-fit", "off", "-ot", f"{cfg_data['map_guided_decode_gini']['cpu_ot_regex']}=CPU"]),
        ("map_guided_gini_per_byte",    args.llama_server, ["-ngl", "99", "-fit", "off", "-ot", f"{cfg_data['map_guided_gini_per_byte']['cpu_ot_regex']}=CPU"]),
        ("llama_b13522_moe_cache_fit",  args.llama_server, ["--moe-cache-fit"]),
    ]
    if args.chonk_server:
        plan.append(("chonk_v120_moe_cache_fit", args.chonk_server, ["--moe-cache-fit"]))

    summary = {}
    for name, bin_p, extra in plan:
        if only and name not in only:
            continue
        try:
            r = run_one(name, bin_p, args.model, extra, prompts, out_dir)
            summary[name] = {
                "load_s": r["load_s"],
                "cuda0_model_mib": r["residency"]["cuda0_model_mib"],
                "cpu_mapped_sum_mib": r["residency"]["cpu_mapped_sum_mib"],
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
    (out_dir / "exact_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL SUMMARY ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

"""Multi-budget reasoning-inflation & capability separation analyzer (512 / 1024 / 2048 / 4096 / 8192).

Merges N=128 (1024) trajectories with long4096 and long8192 continuations, verifies prefix parity,
and scores exact prefix slices [:B] across all 5 token budgets using the identical official graders.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile

BUDGETS = [512, 1024, 2048, 4096, 8192]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_meta(path: pathlib.Path) -> dict[str, tuple[str, int, list[int]]]:
    out = {}
    if not path.exists():
        return out
    csv.field_size_limit(10 * 1024 * 1024)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            gids = [int(x) for x in row["gen_ids"].split(",") if x and x != "-"]
            out[row["task_id"]] = (row["domain"], int(row["prompt_len"]), gids)
    return out


def slice_to_budget(gids: list[int], budget: int, eos_id: int = 2) -> tuple[list[int], bool]:
    sub = gids[:budget]
    if eos_id in sub:
        idx = sub.index(eos_id)
        return sub[: idx + 1], False
    truncated = len(sub) >= budget and (not sub or sub[-1] != eos_id)
    return sub, truncated


def extract_choice(text: str) -> str:
    t = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\b([ABCD])\b", t)
    if m:
        return m.group(1)
    m2 = re.search(r"([ABCD])", t)
    return m2.group(1) if m2 else ""


def extract_number(text: str) -> str:
    t = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL).strip()
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", t)
    return nums[-1].replace(",", "") if nums else ""


def extract_tool_call(text: str) -> tuple[str, dict | None]:
    t = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\[TOOL_CALLS\]\s*([A-Za-z0-9_.-]+)\s*\[ARGS\]\s*(\{.*\})", t, flags=re.DOTALL)
    if m:
        name = m.group(1).strip()
        raw = m.group(2).strip()
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw)
            return name, obj if isinstance(obj, dict) else None
        except Exception:
            return name, None
    m2 = re.search(r"\[TOOL_CALLS\]\s*(\[.*\])", t, flags=re.DOTALL)
    if m2:
        try:
            arr = json.loads(m2.group(1))
            if arr and isinstance(arr[0], dict):
                return str(arr[0].get("name", "")), arr[0].get("arguments") if isinstance(arr[0].get("arguments"), dict) else None
        except Exception:
            pass
    return "", None


def grade_one(dom: str, text: str, task: dict, code_cache: dict) -> bool:
    if dom == "ja":
        return extract_choice(text) == str(task.get("expected_answer", "")).strip()
    if dom == "en_math":
        return extract_number(text) == str(task.get("expected_number", "")).replace(",", "").strip()
    if dom == "tools_official":
        pname, pargs = extract_tool_call(text)
        exp_name = task.get("expected_tool_name") or task.get("expected_name") or task.get("expected_tool") or (task.get("expected", {}) or {}).get("name", "")
        exp_args = task.get("expected_arguments") or task.get("expected_args") or (task.get("expected", {}) or {}).get("arguments")
        name_ok = bool(exp_name) and (pname == exp_name)
        args_ok = (pargs == exp_args) if isinstance(exp_args, dict) else (pargs is not None)
        return name_ok and args_ok
    if dom == "code":
        t_clean = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL)
        m_cb = re.search(r"```(?:python)?\s*(.*?)```", t_clean, flags=re.DOTALL)
        code = m_cb.group(1) if m_cb else t_clean
        script = code + "\n" + "\n".join(task.get("test_imports", [])) + "\n" + "\n".join(task.get("test_list", [])) + "\n"
        if script in code_cache:
            return code_cache[script]
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tp = tf.name
        try:
            cp = subprocess.run([sys.executable, tp], capture_output=True, text=True, timeout=5)
            ok = cp.returncode == 0
        except Exception:
            ok = False
        finally:
            pathlib.Path(tp).unlink(missing_ok=True)
        code_cache[script] = ok
        return ok
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step2-dir", default="/work")
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--arms", default="mxfp4_ref,iq2xs,r2_eq_sh_up,r2_full_shallow")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    step2 = pathlib.Path(args.step2_dir)
    tok = MistralTokenizer.from_file(str(pathlib.Path(args.model_dir) / "tekken.json"))
    manifest = {m["task_id"]: m for m in json.loads((step2 / "results/step2_prompts_128.json").read_text(encoding="utf-8"))}
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    code_cache = {}
    per_arm_recs = {}
    report = {"budgets": BUDGETS, "parity_checks": {}, "arms": {}, "mcnemar_vs_mxfp4_ref": {}}

    for arm in arms:
        base_m = load_meta(step2 / f"results/arxiv128/a128_{arm}.meta.tsv")
        m4096 = load_meta(step2 / f"results/long_budget/long4096_{arm}.meta.tsv")
        m8192 = load_meta(step2 / f"results/long_budget/long8192_{arm}.meta.tsv")

        # Prefix parity check on common tasks at <=1024
        n_com = 0
        n_exact = 0
        for tid, (_, _, g4) in m4096.items():
            if tid in base_m:
                n_com += 1
                if g4[:1024] == base_m[tid][2][:1024]:
                    n_exact += 1
        report["parity_checks"][arm] = {"common_tasks": n_com, "exact_1024_prefix_matches": n_exact}

        # Build full trajectory up to 8192 per task
        full_traj = {}
        for tid, (dom, plen, g1) in base_m.items():
            g = g1
            if tid in m8192:
                g = m8192[tid][2]
            elif tid in m4096:
                g = m4096[tid][2]
            full_traj[tid] = (dom, plen, g)

        per_arm_recs[arm] = {}
        report["arms"][arm] = {}
        for b in BUDGETS:
            recs = {}
            tot_ok = tot_tr = tot_tok = 0
            code_ok = code_tr = code_tok = 0
            for tid in sorted(full_traj):
                dom, _, g_full = full_traj[tid]
                sub, tr = slice_to_budget(g_full, b)
                # Note: at b==1024, use exact a128_<arm>_score.json correctness if needed, OR verify exact match!
                text = tok.decode(sub, special_token_policy=SpecialTokenPolicy.KEEP) if sub else ""
                ok = grade_one(dom, text, manifest[tid]["task"], code_cache)
                recs[tid] = {"domain": dom, "correct": ok, "truncated": tr, "gen_len": len(sub)}
                tot_ok += int(ok)
                tot_tr += int(tr)
                tot_tok += len(sub)
                if dom == "code":
                    code_ok += int(ok)
                    code_tr += int(tr)
                    code_tok += len(sub)
            per_arm_recs[arm][b] = recs
            n_all = len(full_traj)
            report["arms"][arm][str(b)] = {
                "total": n_all,
                "correct": tot_ok,
                "accuracy_pct": round(tot_ok / n_all * 100, 2),
                "truncated": tot_tr,
                "mean_gen_tokens": round(tot_tok / n_all, 1),
                "total_gen_tokens": tot_tok,
                "tokens_per_correct_all": round(tot_tok / tot_ok, 1) if tot_ok else None,
                "code_correct": code_ok,
                "code_accuracy_pct": round(code_ok / 32 * 100, 2),
                "code_truncated": code_tr,
                "code_mean_gen_tokens": round(code_tok / 32, 1),
                "code_tokens_per_correct": round(code_tok / code_ok, 1) if code_ok else None,
            }

    if "mxfp4_ref" in per_arm_recs:
        for arm in arms:
            if arm == "mxfp4_ref":
                continue
            report["mcnemar_vs_mxfp4_ref"][arm] = {}
            for b in BUDGETS:
                ref_r = per_arm_recs["mxfp4_ref"][b]
                cnd_r = per_arm_recs[arm][b]
                all_loss = sum(1 for t in ref_r if ref_r[t]["correct"] and not cnd_r[t]["correct"])
                all_win = sum(1 for t in ref_r if (not ref_r[t]["correct"]) and cnd_r[t]["correct"])
                c_loss = sum(1 for t in ref_r if ref_r[t]["domain"] == "code" and ref_r[t]["correct"] and not cnd_r[t]["correct"])
                c_win = sum(1 for t in ref_r if ref_r[t]["domain"] == "code" and (not ref_r[t]["correct"]) and cnd_r[t]["correct"])
                report["mcnemar_vs_mxfp4_ref"][arm][str(b)] = {
                    "all_wins_losses": [all_win, all_loss],
                    "all_mcnemar_p": round(exact_mcnemar_p(all_loss, all_win), 5),
                    "code_wins_losses": [c_win, c_loss],
                    "code_mcnemar_p": round(exact_mcnemar_p(c_loss, c_win), 5),
                }

    out_p = pathlib.Path(args.out_json)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out_p}")
    for arm in arms:
        print(f"=== {arm} (parity: {report['parity_checks'][arm]}) ===")
        for b in BUDGETS:
            st = report["arms"][arm][str(b)]
            mc = report["mcnemar_vs_mxfp4_ref"].get(arm, {}).get(str(b), {})
            p_str = f" p_all={mc['all_mcnemar_p']:.4f} p_code={mc['code_mcnemar_p']:.4f}" if mc else ""
            print(f"  max_gen={b:4d}: ALL {st['correct']:3d}/128 ({st['accuracy_pct']:5.2f}%) tr={st['truncated']:2d} tok/ok={st['tokens_per_correct_all']:5.1f} | CODE {st['code_correct']:2d}/32 ({st['code_accuracy_pct']:5.2f}%) tr={st['code_truncated']:2d} mean_tok={st['code_mean_gen_tokens']:6.1f} tok/ok={st['code_tokens_per_correct']}{p_str}")


if __name__ == "__main__":
    main()

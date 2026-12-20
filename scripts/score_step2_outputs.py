"""Score Step 2 greedy_gen outputs (.meta.tsv) using exact official tekken.json decoding
and fresh_tasks_128.json graders (ja Belebele, code MBPP, en_math GSM8K, tools_official v15).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys

def extract_choice(text: str) -> str:
    # Strip [THINK]...[/THINK]
    t = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\b([ABCD])\b", t)
    if m: return m.group(1)
    m2 = re.search(r"([ABCD])", t)
    return m2.group(1) if m2 else ""

def extract_number(text: str) -> str:
    t = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL).strip()
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", t)
    return nums[-1].replace(",", "") if nums else ""

def extract_tool_call(text: str) -> tuple[str, dict | None]:
    t = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL).strip()
    # Mistral v15: [TOOL_CALLS]name[ARGS]{...} or {"name": ..., "arguments": ...}
    m = re.search(r"\[TOOL_CALLS\]\s*([A-Za-z0-9_.-]+)\s*\[ARGS\]\s*(\{.*\})", t, flags=re.DOTALL)
    if m:
        name = m.group(1).strip()
        raw = m.group(2).strip()
        try:
            # Parse first JSON object cleanly
            dec = json.JSONDecoder()
            obj, _ = dec.raw_decode(raw)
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-tsv", required=True)
    ap.add_argument("--prompts-json", required=True)
    ap.add_argument("--model-dir", default="/models/mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--max-gen", type=int, default=512)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    tok = MistralTokenizer.from_file(str(pathlib.Path(args.model_dir) / "tekken.json"))
    manifest = {m["task_id"]: m for m in json.loads(pathlib.Path(args.prompts_json).read_text(encoding="utf-8"))}

    results = []
    by_dom = {}
    with pathlib.Path(args.meta_tsv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tid = row["task_id"]
            dom = row["domain"]
            gids = [int(x) for x in row["gen_ids"].split(",") if x and x != "-"]
            text = tok.decode(gids, special_token_policy=SpecialTokenPolicy.KEEP) if gids else ""
            task = manifest[tid]["task"]
            truncated = len(gids) >= args.max_gen and (not gids or gids[-1] != 2)

            ok = False
            detail = {}
            if dom == "ja":
                pred = extract_choice(text)
                exp = str(task.get("expected_answer", "")).strip()
                ok = (pred == exp)
                detail = {"pred": pred, "expected": exp}
            elif dom == "en_math":
                pred = extract_number(text)
                exp = str(task.get("expected_number", "")).replace(",", "").strip()
                ok = (pred == exp)
                detail = {"pred": pred, "expected": exp}
            elif dom == "code":
                # Execute MBPP test assertions cleanly in isolated namespace
                t_clean = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.DOTALL)
                m_cb = re.search(r"```(?:python)?\s*(.*?)```", t_clean, flags=re.DOTALL)
                code = m_cb.group(1) if m_cb else t_clean
                import subprocess, tempfile
                script = code + "\n" + "\n".join(task.get("test_imports", [])) + "\n" + "\n".join(task.get("test_list", [])) + "\n"
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                    tf.write(script)
                    tp = tf.name
                try:
                    cp = subprocess.run([sys.executable, tp], capture_output=True, text=True, timeout=5)
                    ok = (cp.returncode == 0)
                    detail = {"rc": cp.returncode, "err": (cp.stderr or "")[-200:]}
                except Exception as e:
                    ok = False
                    detail = {"err": str(e)}
                finally:
                    pathlib.Path(tp).unlink(missing_ok=True)
            elif dom == "tools_official":
                pname, pargs = extract_tool_call(text)
                exp_name = task.get("expected_tool_name") or task.get("expected_name") or task.get("expected_tool") or (task.get("expected", {}) or {}).get("name", "")
                exp_args = task.get("expected_arguments") or task.get("expected_args") or (task.get("expected", {}) or {}).get("arguments")
                name_ok = bool(exp_name) and (pname == exp_name)
                args_ok = (pargs == exp_args) if isinstance(exp_args, dict) else (pargs is not None)
                ok = name_ok and args_ok
                detail = {"pred_name": pname, "pred_args": pargs, "exp_name": exp_name, "exp_args": exp_args, "name_ok": name_ok, "args_ok": args_ok}

            rec = {
                "task_id": tid, "domain": dom, "gen_len": len(gids),
                "truncated": truncated, "correct": ok, "detail": detail,
                "text_preview": text[:400],
            }
            results.append(rec)
            by_dom.setdefault(dom, []).append(rec)

    summary = {
        "total": len(results),
        "correct": sum(1 for r in results if r["correct"]),
        "accuracy": round(sum(1 for r in results if r["correct"]) / len(results), 4) if results else 0.0,
        "truncated": sum(1 for r in results if r["truncated"]),
        "per_domain": {
            d: {
                "n": len(rs),
                "correct": sum(1 for r in rs if r["correct"]),
                "accuracy": round(sum(1 for r in rs if r["correct"]) / len(rs), 4),
                "truncated": sum(1 for r in rs if r["truncated"]),
                "mean_gen_tokens": round(sum(r["gen_len"] for r in rs) / len(rs), 1),
            }
            for d, rs in sorted(by_dom.items())
        },
        "records": results,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out_json}: {summary['correct']}/{summary['total']} ({summary['accuracy']*100:.1f}%) trunc={summary['truncated']}")
    for d, st in summary["per_domain"].items():
        print(f"  {d:15s}: {st['correct']}/{st['n']} ({st['accuracy']*100:.1f}%) mean_tok={st['mean_gen_tokens']} trunc={st['truncated']}")

if __name__ == "__main__":
    main()

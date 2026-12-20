"""Build fixed Step 2 evaluation dataset from fresh_tasks_128.json using official
mistral_common v15 tokenization (identical to eval_p2_and_tasks.py).
Outputs TSV for nemochonk_route_probe and JSON manifest with SHA256 hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routing-repo", default="/work_repo")
    ap.add_argument("--model-dir", default="/models/mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--tasks-json", default="/work_repo/fresh_eval_v1/fresh_tasks_128.json")
    ap.add_argument("--per-domain", type=int, default=8, help="Tasks per domain (ja, code, en_math, tools_official)")
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.routing_repo)
    from eval_p2_and_tasks import encode_task_prompt
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tekken = pathlib.Path(args.model_dir) / "tekken.json"
    tok = MistralTokenizer.from_file(str(tekken))
    all_tasks = json.loads(pathlib.Path(args.tasks_json).read_text(encoding="utf-8"))

    selected = []
    for dom in ("ja", "code", "en_math", "tools_official"):
        dom_tasks = [t for t in all_tasks if t.get("domain") == dom]
        # Deterministic slice: first per_domain tasks
        selected.extend(dom_tasks[: args.per_domain])

    lines = ["# task_id\tdomain\tprompt_ids\tgen_ids"]
    manifest = []
    for t in selected:
        pids = [int(x) for x in encode_task_prompt(tok, t)]
        tid = t["task_id"]
        dom = t["domain"]
        lines.append(f"{tid}\t{dom}\t{','.join(map(str, pids))}\t-")
        manifest.append({
            "task_id": tid,
            "domain": dom,
            "prompt_len": len(pids),
            "prompt_ids_sha256": hashlib.sha256(",".join(map(str, pids)).encode()).hexdigest(),
            "task": t,
        })

    pathlib.Path(args.out_tsv).write_text("\n".join(lines) + "\n", encoding="utf-8")
    pathlib.Path(args.out_json).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {len(selected)} tasks -> {args.out_tsv} & {args.out_json}")
    for dom in ("ja", "code", "en_math", "tools_official"):
        lens = [m["prompt_len"] for m in manifest if m["domain"] == dom]
        print(f"  {dom:15s}: n={len(lens)} min={min(lens)} max={max(lens)} mean={sum(lens)/len(lens):.1f}")

if __name__ == "__main__":
    main()

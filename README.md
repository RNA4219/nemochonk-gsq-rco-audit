# NemoChonk-Nano-95B-A7B GSQ-RCO Causal Audit

**Do routing maps transfer across 2-bit mixed-precision quantization?**
Companion artifact archive (paper PDF, arXiv source tarball, audit CSVs, raw JSON outputs, figures, and scripts) for the technical report:

> *Do Routing Maps Transfer Across 2-Bit Mixed-Precision Quantization? A Causal Audit of NemoChonk-Nano-95B-A7B GSQ-RCO on Consumer Hardware* (RNA4219, December 2026)

## Key Findings

1. **Tensor-level granularity & layer-depth confounding:** GSQ-RCO precision is strictly tensor-level (all 512 experts inside each `ffn_{up,down}_exps` tensor share one GGML type). Controlling for layer depth reverses raw positive `decode_gini` correlations (`IQ2_XXS`: raw `r=+0.340` → partial `r=-0.485`, Freedman-Lane `p=0.0090`), while `prefill_decode_pearson_r | depth` remains strongly positive (`+0.447` to `+0.624`).
2. **Decode transfers, Prefill and unseen `ja` do not:** Reusing the MXFP4 Decode map on `IQ2_XS` loses only `0.08 pt` coverage vs. oracle at 16 GiB (`Spearman=0.9952`, Top-10 overlap `0.8628`). Prefill drops to `0.6155` overlap (no better than naive). Leave-One-Domain-Out (LODO) coverage collapses on Japanese (`ja`: `66.06%` vs. `81.28%–86.87%` on English/code/tools).
3. **Causal double dissociation (`N=128`, `max_gen=1024`, `474,796` Decode layer-positions):**
   - `IQ2_XS` drops from `123/128 (96.1%)` to `115/128 (89.8%)` vs. same-backend `MXFP4-ref.gguf` (`p=0.0215`), driven by `code` overthinking/truncation (`31/32 → 22/32`, `p=0.00391`).
   - Restoring deep `down_exps` (`R1: L30/34/37`, `+1.09 GiB`) reduces output logit error (`|Δlogp|: 0.1939 → 0.1885`) without moving routing (`+0.0003`).
   - Equal-byte shallow restorations (`L3/4/5`, `+1.23 GiB`) recover unedited downstream `blk.8` routing (`up: +1.64 pt`, `down: +2.58 pt`), and `R2-full` (`L3/4/5/7`, `+3.28 GiB`) jumps `blk.8` by `+12.27 pt` (`98.38%`), yet **all four surgical arms remain at `117–119/128` (`trunc=7–9`)**, falsifying the hypothesis that `code` overthinking is localized to a few layers.
4. **RTX 3090 (24 GiB) placement verdict:** Static tensor-level `-ot` map placement gives **no speedup** (`28.5–34.3` vs. `33.9 tok/s`). Dynamic LRU expert caching (`llama.cpp b13522 -cmoe --moe-cache-mib 15360`) hits `46.62 tok/s` (`+37.4%`, `1.62×` suite speedup), `IQ2_XXS` hits `51.51–56.06 tok/s` (`-1.19 GiB` VRAM, `-3.98 GB` RAM), and fixed `16 GiB` under higher desktop VRAM triggers a Windows WDDM shared-memory spill (`-29%` throughput).

## Pinned Sources

- Routing map: `RNA4219/nemochonk-nano-routing-map` (`e3e8a4174b497e78fb9d8cd0f3dac4ecbb280365`)
- Base model: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`9cd610c3f4de49ebdaed5ca745acee74757713d6`; verified identical weights to `734979ee6f2e`, `README.md` diff only)
- GSQ-RCO GGUF: `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` (`86213ed91d5ffa6d5f0968286fbf70b683d6a879`)
  - `IQ2_XS`: `32,437,297,664 B`, SHA-256 `0a1876e508ebd4f14991d022bc9de944501cc90c40d26a7c095d989029e0e0cd`
  - `IQ2_XXS`: `28,206,656,000 B`, SHA-256 `c795417273b5b66301989698e761a52b86bc68b2eb1a3529a3cd42b091f66126`
- Inference backend: `llama.cpp b13522` (`66ec941`)

## Repository Layout

- `paper/main.pdf` — Compiled 6-page technical report
- `paper/arxiv_submit.tar.gz` — Clean arXiv source bundle (`main.tex` + `figs/*.pdf`)
- `paper/figs/` — Vector PDF and 300 DPI PNG figures (`fig1`–`fig6`)
- `csv/` — Layer correspondence, expert correspondence, and live GGUF tensor audit CSVs
- `results/` — Raw JSON outputs for Step 1, Phase 1 (`N=128`), Step 3 (`IQ2_XS`), Phase 2 (`IQ2_XXS` & cache sweep), and DGX MTP/`sakiyomi` appendix
- `scripts/` — Reproducible analysis, surgical restore, scoring, benchmarking, and plotting scripts
- `SHA256SUMS.txt` — Checksums for all archived artifacts

## License

Code, CSV audits, figures, and JSON logs in this repository are released under the **MIT License**. Upstream model weights remain under their respective licenses and are not redistributed here.

---

# 日本語概要（NemoChonk-Nano-95B-A7B GSQ-RCO 因果監査）

本リポジトリは、2-bit 混合精度量子化（GSQ-RCO）前後で MoE ルーティング地図が転移するかを実測・因果検証したテクニカルレポートの付属データ・再現スクリプト一式です。

## 主な知見

1. **テンソル単位粒度と層深さ交絡**: GSQ-RCO の精度混在はテンソル単位のみです。層深さを制御すると `decode_gini` の正相関は負／無相関へ反転（`IQ2_XXS`: `raw +0.340 → partial -0.485`, `p=0.0090`）する一方、Prefill–Decode 一致度は正相関を維持（`+0.447〜+0.624`）します。
2. **Decode は転移、Prefill・未知日本語は不可**: MXFP4 の Decode 地図は `IQ2_XS` へ `0.08 pt` のロスで転移（16 GiB, `Spearman=0.9952`）。一方 Prefill は `0.6155` 重複で効果なし、LODO では日本語（`ja`）が `66.06%` へ大幅低下します。
3. **N=128 因果アブレーションと二重解離**: 同一バックエンド `MXFP4-ref.gguf` に対し `IQ2_XS` は `123/128 → 115/128`（`p=0.0215`）と有意に悪化し、全純増誤答が `code` の過思考・打ち切りに集中しました。深層 `R1` はロジット誤差を改善しルーティング不変、浅層 `R2` は未編集 `blk.8` ルーティングを最大 `+12.27 pt` 回復しますが、全復元群とも正答率は `117–119/128`（`trunc=7–9`）に留まり、過思考は残りの層に分散していることが判明しました。
4. **RTX 3090（24 GiB）配置判定**: 静的 `-ot` 地図配置は高速化なし（`28.5–34.3` vs `33.9 tok/s`）。動的 LRU キャッシュ（`--moe-cache-mib`）で `IQ2_XS` が `46.62–48.00 tok/s`（`+37%`）、`IQ2_XXS` が `51.51–56.06 tok/s` に到達します。また Windows でデスクトップ VRAM 増加時に固定 `16 GiB` を指定すると WDDM 共有メモリ溢れで `-29%` 急落します。

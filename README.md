# NemoChonk-Nano-95B-A7B GSQ-RCO Causal Audit

Companion artifact archive (6-page PDF, arXiv source bundle, audit CSVs, raw JSON logs, figures, and scripts) for the technical report *Do Routing Maps Transfer Across 2-Bit Mixed-Precision Quantization? A Causal Audit of NemoChonk-Nano-95B-A7B GSQ-RCO on Consumer Hardware* (RNA4219, December 2026).

## Key Findings

1. Tensor-level granularity and layer-depth confounding. GSQ-RCO precision is strictly tensor-level (all 512 experts inside each `ffn_{up,down}_exps` tensor share one GGML type). Controlling for layer depth reverses raw positive `decode_gini` correlations (`IQ2_XXS`: raw `r=+0.340` to partial `r=-0.485`, Freedman-Lane `p=0.0090`), while `prefill_decode_pearson_r | depth` remains positive (`+0.447` to `+0.624`).
2. Decode transfers, Prefill and unseen `ja` do not. Reusing the MXFP4 Decode map on `IQ2_XS` loses only `0.08 pt` coverage vs. oracle at `16 GiB` (`Spearman=0.9952`, Top-10 overlap `0.8628`). Prefill drops to `0.6155` overlap (no better than naive). Leave-One-Domain-Out (LODO) coverage drops on Japanese (`ja`: `66.06%` vs. `81.28%–86.87%` on English, code, and tools).
3. Causal double dissociation (`N=128`, `max_gen=1024`, `474,796` Decode layer-positions). `IQ2_XS` drops from `123/128 (96.1%)` to `115/128 (89.8%)` vs. same-backend `MXFP4-ref.gguf` (`p=0.0215`), driven by `code` overthinking/truncations (`31/32` to `22/32`, `p=0.00391`). Deep `down` restoration (`R1: L30/34/37`, `+1.09 GiB`) reduces output logit error (`|Δlogp|: 0.1939` to `0.1885`) without moving routing (`+0.0003`). Equal-byte shallow restorations (`L3/4/5`, `+1.23 GiB`) recover unedited downstream `blk.8` routing (`up: +1.64 pt`, `down: +2.58 pt`), and `R2-full` (`L3/4/5/7`, `+3.28 GiB`) jumps `blk.8` by `+12.27 pt` (`98.38%`), yet all four surgical arms remain at `117–119/128` (`trunc=7–9`, n.s. vs. `IQ2_XS`).
4. RTX 3090 (24 GiB) placement verdict. Static tensor-level `-ot` map placement gives no speedup (`28.5–34.3` vs. `33.9 tok/s`). Dynamic LRU caching (`llama.cpp b13522 -cmoe --moe-cache-mib 15360`) hits `46.62 tok/s` (`+37.4%`, `1.62×` wall-time speedup; `1.59×` effective tok/s), `IQ2_XXS` hits `51.51–56.06 tok/s` (`-1.19 GiB` VRAM, `-3.88 GiB` RAM at `15 GiB` cache), and fixed `16 GiB` under higher desktop VRAM triggers a Windows WDDM shared-memory spill (`+1,057 MiB` RAM, `-29%` throughput).

## Pinned Sources

| Artifact | Revision | Checksum / Note |
|---|---|---|
| `RNA4219/nemochonk-nano-routing-map` | `e3e8a4174b497e78fb9d8cd0f3dac4ecbb280365` | Published MXFP4 routing map |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `9cd610c3f4de49ebdaed5ca745acee74757713d6` | Same weights as `734979ee6f2e` (`README.md` diff only) |
| `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` | `86213ed91d5ffa6d5f0968286fbf70b683d6a879` | `IQ2_XS` `32,437,297,664 B` (`0a1876e5...0e0cd`); `IQ2_XXS` `28,206,656,000 B` (`c7954172...6126`) |
| `ggml-org/llama.cpp` | `b13522` (`66ec941`) | CUDA inference backend |

## Repository Layout

| Path | Contents |
|---|---|
| `paper/main.pdf` | Compiled 6-page technical report with bibliography |
| `paper/arxiv_submit.tar.gz` | Clean arXiv source bundle (`main.tex` and `figs/*.pdf`) |
| `paper/figs/` | Vector PDF and 300 DPI PNG figures (`fig1` to `fig6`) |
| `csv/` | Layer correspondence, expert correspondence, and live GGUF tensor audit CSVs |
| `results/` | Raw JSON outputs for Step 1, Phase 1 (`N=128`), Step 3 (`IQ2_XS`), Phase 2 (`IQ2_XXS` and cache sweep), and DGX MTP/`sakiyomi` appendix |
| `scripts/` | Analysis, surgical restore, scoring, benchmarking, and plotting scripts |
| `SHA256SUMS.txt` | Checksums for all archived artifacts |

## License

Code, CSV audits, figures, and JSON logs in this repository are released under the MIT License. Upstream model weights remain under their respective licenses and are not redistributed here.

---

# 日本語概要（NemoChonk-Nano-95B-A7B GSQ-RCO 因果監査）

このリポジトリは、2-bit 混合精度量子化（GSQ-RCO）の前後で MoE ルーティング地図が転移するかを実測と因果介入で検証したテクニカルレポートの付属アーカイブです。6ページの PDF、arXiv 投稿用ソース、対応表 CSV、生 JSON ログ、図表、再現スクリプトをまとめています。

主な結果は4点です。

第一に、GSQ-RCO の精度混在はテンソル単位のみで、層内の全512 Expert が同じ GGML 型を共有します。層深さを制御すると `decode_gini` の正相関は負または無相関へ反転し（`IQ2_XXS`: `raw +0.340` から `partial -0.485`, `p=0.0090`）、Prefill と Decode の一致度のみが正相関を保ちます（`+0.447` から `+0.624`）。

第二に、MXFP4 の Decode 地図は `IQ2_XS` へ `0.08 pt` のロスで転移します（`16 GiB`, `Spearman=0.9952`, Top-10 重複 `0.8628`）。一方、Prefill は重複率 `0.6155` で転移せず、Leave-One-Domain-Out 評価では日本語（`ja`）のカバー率が `66.06%` まで下がります（英語・コード・ツールは `81.28%` から `86.87%`）。

第三に、同一バックエンドの `MXFP4-ref.gguf` と比べた `N=128` 評価（`max_gen=1024`, `474,796` Decode 層位置）で、`IQ2_XS` は `123/128` から `115/128`（`p=0.0215`）へ有意に低下し、純増誤答はすべて `code` の過思考による打ち切りでした（`31/32` から `22/32`, `p=0.00391`）。深層 `down` 復元（`R1: L30/34/37`, `+1.09 GiB`）はルーティングをほぼ動かさずにロジット誤差を下げました（`|Δlogp|: 0.1939` から `0.1885`）。浅層復元（`L3/4/5`, `+1.23 GiB` および `L3/4/5/7`, `+3.28 GiB`）は未編集の `blk.8` ルーティングを最大 `+12.27 pt` 回復しましたが、4つの復元群はいずれも正答率が `117–119/128`（打ち切り `7–9` 件）にとどまりました。

第四に、RTX 3090（`24 GiB`）では静的な `-ot` 地図配置で速度が伸びません（`28.5–34.3 tok/s` 対 `33.9 tok/s`）。動的 LRU キャッシュ（`llama.cpp b13522 -cmoe --moe-cache-mib 15360`）は `46.62 tok/s`（`+37.4%`、実行時間比 `1.62×`）に達し、`IQ2_XXS` は `51.51–56.06 tok/s`（`15 GiB` キャッシュ時で VRAM `-1.19 GiB`、RAM `-3.88 GiB`）を記録しました。Windows でデスクトップ側の VRAM 使用量が増えた状態に固定 `16 GiB` を指定すると、WDDM 共有メモリへ `+1,057 MiB` 溢れて実効スループットが `29%` 低下しました。

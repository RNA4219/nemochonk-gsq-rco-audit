# NemoChonk-Nano-95B-A7B GSQ-RCO Causal Audit

Companion artifact archive (9-page PDF, arXiv source bundle, audit CSVs, raw JSON logs, figures, and scripts) for the technical report *Do Routing Maps Transfer Across 2-Bit Mixed-Precision Quantization? A Causal Audit of NemoChonk-Nano-95B-A7B GSQ-RCO on Consumer Hardware* (RNA4219, December 2026).

## Key Findings

1. Tensor-level granularity and layer-depth confounding. GSQ-RCO precision is strictly tensor-level (all 512 experts inside each `ffn_{up,down}_exps` tensor share one GGML type). Controlling for layer depth reverses raw positive `decode_gini` correlations (`IQ2_XXS`: raw `r=+0.340` to partial `r=-0.485`, Freedman-Lane `p=0.0090`), while `prefill_decode_pearson_r | depth` remains positive (`+0.447` to `+0.624`).
2. Decode transfers, Prefill and unseen `ja` do not. At `16 GiB` GPU expert budget, same-sample MXFP4 Decode routing trails the `IQ2_XS` oracle by only `0.08 pt` (`93.83%` vs. `93.91%`; `Spearman=0.9952`, Top-10 overlap `0.8628`), whereas the published out-of-sample map trails oracle by `7.37 pt` (`86.54%`, `7.29 pt` from calibration-corpus shift). Prefill drops to `0.6155` overlap, and Leave-One-Domain-Out (LODO) coverage collapses on unseen Japanese (`ja`: `66.06%` vs. `81.28%–86.87%` on English, code, and tools).
3. Three-way decoupling across 8 arms (`N=128`, `max_gen=1024`, `474,796` Decode layer-positions, `17,085` logits). Under identical cold-cache `llama.cpp b13522` execution, `IQ2_XS` drops from `123/128 (96.1%)` to `115/128 (89.8%)` vs. `MXFP4-ref.gguf` (`p=0.0215`), driven by `code` truncations (`31/32` to `22/32`, `p=0.00391`). Across six surgical tensor-restoration arms (`R1` deep, `R-mid-dn` mid-layer, `R-rand-3` random seed-42, `R2-eq-dn`/`R2-eq-up` shallow `+1.23 GiB`, and `R2-full` shallow `+3.28 GiB`), matched-offset downstream routing closure decays with depth (`22.4%` shallow to `10.6%` mid to `1.0%` deep; `88.3%` on `R2-full` at `blk.8`), output-logit error `|Δlogp|` reaches its minimum on `R-rand-3` (`0.1755`) and `R-mid-dn` (`0.1759`), yet all surgical arms remain statistically non-significant vs. `IQ2_XS` (`116–120/128`, `p >= 0.0625`).
4. Capability preservation vs. quantization-induced reasoning inflation (`max_gen=512–8192`). Extending generation budgets to `4096–8192` tokens (`39/39` bit-exact 1,024-token prefix parity across four arms) recovers `IQ2_XS` accuracy to `122/128` vs. `124/128` on `MXFP4-ref` (exact McNemar `p=0.6875`, n.s.), rescuing `6/9` lost `code` tasks (`22` to `28/32`). Decoding all 32 `code` `[THINK]...[/THINK]` traces shows self-doubt/backtracking markers surge `8.19×` (`31` to `254`), inflating `code` tokens per solved task by `2.99×` at `B=4096` (`331.0` to `989.6`) and `4.17×` at `B=8192` (`1,380.7`), offsetting the ~`2×` per-token memory-bandwidth speedup of 2-bit compression.
5. RTX 3090 (24 GiB) placement and runtime non-invariance. Static tensor-level `-ot` map placement gives no speedup (`28.5–34.3` vs. `33.9 tok/s`). Dynamic LRU caching (`-cmoe --moe-cache-mib 15360`) hits `46.62 tok/s` (`+37.4%`, `1.62×` wall-time speedup), `IQ2_XXS` hits `51.51–56.06 tok/s` (`-1.19 GiB` VRAM, `-3.88 GiB` RAM at `15 GiB`), and fixed `16 GiB` under higher desktop VRAM spills `+1.03 GiB` into Windows WDDM shared memory (`-29%`). Changing Prefill chunking (`ub=128`), 4-way concurrency, warm prefix KV caches, or mixed CPU/CUDA `-ot` kernels causes `40.6%–71.9%` greedy trajectory divergence (driven by `-21.7%` `code` Top-1/Top-2 logit-margin compression), but accuracy flips remain symmetric (`28–30/32`, all McNemar `p >= 0.50`).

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
| `paper/main.pdf` | Compiled 9-page technical report with bibliography |
| `paper/arxiv_submit.tar.gz` | Clean arXiv source bundle (`main.tex` and `figs/fig1..fig7.pdf`) |
| `paper/figs/` | Vector PDF and 300 DPI PNG figures (`fig1` to `fig7`) |
| `csv/` | Layer correspondence, expert correspondence, and live GGUF tensor audit CSVs |
| `results/` | Raw JSON outputs for Step 1, `N=128` 8-arm ablation, multi-budget `512–8192` sweep, logit-margin audit, RTX 3090 placement/cache sweep, RTX 3090 runtime invariance suite, and DGX MTP/`sakiyomi` appendix |
| `scripts/` | Analysis, surgical restore, scoring, multi-budget, invariance, benchmarking, and plotting scripts |
| `SHA256SUMS.txt` | Checksums for all archived artifacts |

## License

Code, CSV audits, figures, and JSON logs in this repository are released under the MIT License. Upstream model weights remain under their respective licenses and are not redistributed here.

---

# 日本語概要（NemoChonk-Nano-95B-A7B GSQ-RCO 因果監査）

このリポジトリは、2-bit 混合精度量子化（GSQ-RCO）の前後で MoE ルーティング地図が転移するかを実測と因果介入で検証したテクニカルレポートの付属アーカイブです。9ページの PDF、arXiv 投稿用ソース、対応表 CSV、生 JSON ログ、図表、再現スクリプトを収録しています。

主な結果は5点です。

第一に、GSQ-RCO の精度混在はテンソル単位のみで、層内の全512 Expert が同じ GGML 型を共有します。層深さを制御すると `decode_gini` の正相関は負または無相関へ反転し（`IQ2_XXS`: `raw +0.340` から `partial -0.485`, `p=0.0090`）、Prefill と Decode の一致度のみが正相関を保ちます（`+0.447` から `+0.624`）。

第二に、同一サンプル上の MXFP4 Decode 地図は `IQ2_XS` オラクルに対して `0.08 pt` の差で転移します（`16 GiB`, `93.83%` 対 `93.91%`, `Spearman=0.9952`, Top-10 重複 `0.8628`）。公開済みの別コーパス地図では `86.54%`（オラクル比 `-7.37 pt`、うち `7.29 pt` はキャリブレーションデータの分布差）となり、Prefill（重複率 `0.6155`）および未学習ドメインの日本語（Leave-One-Domain-Out カバー率 `66.06%`）ではカバー率が下がります。

第三に、同一バックエンド・Cold Cache で統一した `N=128` 評価（`max_gen=1024`, `474,796` Decode 層位置, `17,085` ロジット位置）では、`IQ2_XS` が `123/128` から `115/128`（`p=0.0215`）へ低下し、純増誤答は `code` の打ち切りに集中しました（`31/32` から `22/32`, `p=0.00391`）。浅層・中間層・深層・ランダムの6通りの部分精度復元を比較すると、同じ下流距離（`Δk = +1..+3`）でのルーティング回復率は深さとともに減衰し（浅層 `22.4%`、中間層 `10.6%`、深層 `1.0%`）、ロジット誤差 `|Δlogp|` はランダム3テンソル復元（`0.1755`）と中間層復元（`0.1759`）で最小になりましたが、1,024 トークン予算での正答率はいずれも `116–120/128`（`p >= 0.0625`）にとどまりました。

第四に、生成上限を `512` から `8,192` トークンまで伸ばすと、`4,096` トークン時点で `IQ2_XS` の正答率は `122/128`（`MXFP4-ref` は `124/128`, `p=0.6875`）まで回復し、`code` で失われた9問中6問が完走して正解しました。32問の `[THINK]...[/THINK]` を解析すると、自己検算や迷いを示す遷移語が `31` 回から `254` 回（`8.19×`）に増えており、`code` 1問正解あたりの生成トークン数は `4,096` 枠で `2.99×`（`331.0` から `989.6`）、`8,192` 枠で `4.17×`（`1,380.7`）へ膨張して 2-bit 化の速度利得を相殺します。

第五に、RTX 3090（`24 GiB`）では静的な `-ot` 配置で速度が伸びず、動的 LRU キャッシュ（`-cmoe --moe-cache-mib 15360`）が `46.62 tok/s`（`+37.4%`、実行時間比 `1.62×`）、`IQ2_XXS` が `51.51–56.06 tok/s` を記録しました（Windows で余裕なく固定 `16 GiB` を指定すると WDDM 共有メモリへ `+1.03 GiB` 溢れて `-29%` 低下）。また Prefill 分割幅、4並列処理、Prefix KV キャッシュ再利用、CPU/CUDA カーネル混在によって `temp=0` でも `40.6%–71.9%` の軌道分岐が起きますが、正誤の入れ替わりは対称（`28–30/32`, `p >= 0.50`）であり、計算経路の非不変性と重み量子化による推論長膨張は明確に区別されます。

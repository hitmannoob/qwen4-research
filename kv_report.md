# 15× Smaller, 4× Faster KV Cache Without Retraining: Post-Hoc Cross-Layer Latent Sharing, Layer Pruning, and Fused Triton INT4 Kernels on Qwen4-35B-A3B

*Part II · Runs 8–11 · Qwen/Qwen4-35B-A3B*

## Abstract & TL;DR

Post-hoc cross-layer latent sharing (X-MLA) reduced the physically allocated full-attention KV tensors **15.06×**, from **20.00 GiB to 1.33 GiB** at **1,048,576 tokens**. On an NVIDIA RTX PRO 6000 Blackwell Server Edition, the matching latent-only Triton attention workload ran **4.14× faster** than native bf16 PyTorch SDPA at **B=1, 256k**. A second kernel that matches Qwen4’s **64-dimensional partial-RoPE geometry** used **10.04×** less KV storage by byte accounting and ran **2.98× faster** at the same shape. Both latency results are standalone attention measurements. The archived JSON labels binary sizes as GB. This report uses GiB.

In live-model hook ablations, five-anchor X-MLA with simulated INT4 passed **30/30 needle-in-a-haystack (NIAH) probes across the 8k–32k buckets**. Five-anchor KV sharing with INT4 reached **85.6%** aggregate accuracy without a low-rank projection, with a separately measured **7.53×** packed footprint. Bypassing **L3+L7** removes **5% of decoder blocks** and, with INT4 on surviving layers, reached **88.8% versus 89.6%** at **5× nominal KV compression**. That setting preserved **30/30** NIAH with **12/20** code passes. The hooks simulate removal and a smaller cache. The experiment records no checkpoint weight-byte reduction or full-model tokens-per-second gain.

## 1. Motivation & exact Qwen4 KV architecture

The text decoder has a **3:1 hybrid schedule** of **30 Gated DeltaNet** and **10 indexed QSA full-attention** blocks, with full attention at **L3, L7, L11, L15, L19, L23, L27, L31, L35 and L39** (zero-based). The captured full-attention geometry has **16 query heads**, `num_kv_heads=2` and `head_dim=256`. Each token therefore costs **10 × 2 (K and V) × 2 (KV heads) × 256 × 2 (bf16 bytes) = 20,480 B** in full-attention K/V tensors. This accounting excludes the indexer, DeltaNet recurrent state, allocator overhead and weights. The capture records a fused indexer projection with `index_qk_size=640`. The Run 9 harness describes a QSA selection budget of **2,048 tokens** (`indexer_budget=2048` in the study specification) and evaluates retrieval from prompts longer than that budget. The captured geometry omits the budget field. [Run 8 geometry](results/run8_kv/run8_kv/kv_diagnostics.json) · [Harness](qwen_modal.py) · [Part I architecture](report.md)

The kernel uses `partial_rotary_factor=0.25`, or **64 of 256** key dimensions per head. That leaves **75% of K** and **100% of V** free of rotary position embedding. For an affine key reconstruction, its RoPE-free linear map can move to the query side. A key bias constant across cached positions cancels in softmax in that RoPE-free subspace. The value map can move after the weighted sum, with the value bias added once because attention weights sum to one. The rotary component requires position-specific treatment, which motivates storing post-RoPE keys separately. The identity applies where the model exposes the affine maps. The live hook intervenes upstream of key normalization and RoPE, whose treatment remains part of the serving work. [Triton implementation](triton_xmla_kv.py) · [Hook implementation](qwen_modal.py)

- **Cross-Layer Attention (CLA).** Brandon et al. (2024) learn a layer-sharing architecture in training. Our fixed checkpoint uses selected causal anchors and calibrated reconstruction maps for downstream layers. Sharing storage can still entail rereading that storage at each layer. [Brandon et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e23d020c18e4c40d81c6a0fc7a46f68-Abstract-Conference.html)
- **DeepSeek MLA.** DeepSeek-V2 learns a joint KV latent in its attention architecture, absorbs linear maps and carries rotary information separately. X-MLA fits separate K and V subspaces in an existing checkpoint and shares the resulting latents across depth. [DeepSeek-V2](https://arxiv.org/abs/2405.04434)
- **MiniCache.** MiniCache also exploits adjacent-layer KV redundancy after training. It merges directions while retaining magnitudes and protects dissimilar states. X-MLA uses causal anchors and affine prediction. [MiniCache](https://arxiv.org/abs/2405.14366)
- **Palu and TransMLA.** Palu already combines post-training low-rank KV projection with quantization. TransMLA converts pretrained GQA to MLA and describes fine-tuning to recover quality after compression. Our experiments combine depth sharing, calibrated low-rank projection and INT4 on the frozen hybrid checkpoint, and isolate the resulting attention kernel cost. [Palu](https://arxiv.org/abs/2407.21118) · [TransMLA](https://arxiv.org/abs/2502.07864)

## 2. Why hidden-state reconstruction fails while KV-space compression succeeds (Run 8)

A projection hook captures K and V before normalization and RoPE. Diagnostics use **14,885 capture tokens**, split into **11,908 fit** and **2,977 validation tokens**. Joint SVD over all full-attention layers reaches **R² = 0.9040** and **mean cosine = 0.9638** at **10×** dimensional compression (rank **1,024**). This is an offline reconstruction diagnostic with access to the whole depth stack. Causal X-MLA instead encodes an anchor’s K and V and decodes each downstream consumer from the most recent prior anchor. Ridge prediction between adjacent full-attention blocks gives K **R² = 0.9465** for **L27→L31** and **0.9288** for **L31→L35**. Their V scores, **0.8222** and **0.7232**, expose a reconstruction asymmetry hidden by the joint average. [Run 8 diagnostics](results/run8_kv/run8_kv/kv_diagnostics.json)

The four residual streams also show different linear readouts. From the **L19** anchor, the highest mean K R² among individual streams is **0.7570** (Stream 1), and the highest mean V R² is **0.7104** (Stream 3), averaged across all full-attention targets. These are probe results. The matched rank-budget intervention gives stronger functional evidence. At **4×**, value-heavy SVD (K/V ranks **64/192**) retained **23/25 math (92%)** and **18/20 long_kv**. Key-heavy SVD (**192/64**) retained **20/20 long_kv (100%)** and **10/25 math** in the original Run 8 log. The trade-off is task-specific and depends on the rank allocation. [Run 8 diagnostics](results/run8_kv/run8_kv/kv_diagnostics.json) · [Original Run 8 log](results/run8_kv/run8_kv/progress.log) · [Combo summary](results/run8_kv_combo/summary.json)

H2KV reduces the materialized hidden state with PCA, then fits K/V regressors to that representation. X-MLA spends the same latent budget on the tensors attention consumes. With five anchors and **5,120 B/token** of nominal bf16 storage, `h2kv_5anc_4x` scored **30.0%**, with **0/20 copy_kv** and **1/20 long_kv**. `xmla_5keep_4x` scored **94.4%**, matching its baseline and passing **20/20** on each retrieval task. The result identifies a failure of this bottleneck and linear predictor. Later K/V can depend on computation absent at an earlier hidden anchor, and PCA need not preserve the directions attention needs. [Run 8 combo summary](results/run8_kv_combo/summary.json) · [Fitting and hooks](qwen_modal.py)

![KV Figure 2](figures/kv_fig2_mechanistic.svg)

## 3. Post-hoc KV compression up to 32k context (Runs 8–10a)

Run 8’s equal-budget result motivated two recipes. **KV sharing** keeps selected anchors’ native-width K/V and fits a ridge map for each downstream consumer. **X-MLA** additionally encodes anchor K and V using separate centered SVD bases, then reconstructs the anchor and predicts downstream K/V from the same latent. The standard five anchors are **L3, L11, L19, L27 and L35**. At rank **256 for K** and **256 for V**, they use a nominal **4×** less bf16 storage. Applying INT4 gives a nominal **16×** ratio before scale bytes. The live hooks perturb pre-normalization, pre-RoPE projections and let the model finish its usual forward path. Runs 9 and 10a use fake quantization and nominal cache sizes. [Harness](qwen_modal.py)

NIAH inserts a synthetic passkey at prespecified depths in a distractor document. The checker looks for the correct passkey as a case-insensitive substring of the model reply. Each aggregate below is a microaverage across tasks. Math is the harness’s GSM8K numeric check. MBPP runs supplied tests on extracted code, and Trivia uses answer matching. The coherence scores, where shown, are means from the checkpoint judge on the standard tasks. [Harness](qwen_modal.py)

### Run 9 · Approximately 2.5k, 4.6k and 6.4k prompt tokens

The NIAH column labels are rounded from logged mean raw-prompt lengths of **2,497**, **4,633** and **6,432** tokens respectively. Each bucket has **15** prompts. The summary’s PPL fields represent a zero-token evaluation and are omitted. [Run 9 summary](results/run9_longctx_kv/summary.json) · [Evaluation rows](results/run9_longctx_kv/rows.jsonl)

| Configuration | Nominal KV | B/token | GSM8K | MBPP | Trivia | 2.5k | 4.6k | 6.4k | Overall | Coherence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1× | 20,480 | 46/50 | 10/20 | 23/25 | 15/15 | 15/15 | 15/15 | 88.57% | 8.83 |
| `kv_quant_int8_2x` | 2× | 10,240 | 46/50 | 12/20 | 23/25 | 15/15 | 15/15 | 15/15 | 90.00% | 8.85 |
| `kv_quant_int4_4x` | 4× | 5,120 | 47/50 | 11/20 | 23/25 | 15/15 | 15/15 | 15/15 | 90.00% | 8.77 |
| `kv_share_4keep_2.5x` | 2.5× | 8,192 | 44/50 | 9/20 | 23/25 | 15/15 | 15/15 | 15/15 | 86.43% | 8.78 |
| `xmla_5keep_4x` | 4× | 5,120 | 42/50 | 7/20 | 23/25 | 14/15 | 15/15 | 15/15 | 82.86% | 8.64 |
| `xmla_4keep_5x` | 5× | 4,096 | 44/50 | 9/20 | 23/25 | 13/15 | 11/15 | 13/15 | 80.71% | 8.63 |
| `xmla_5keep_5.3x_vh` | 5.33× | 3,840 | 40/50 | 8/20 | 23/25 | 13/15 | 15/15 | 15/15 | 81.43% | 8.65 |
| `xmla_5keep_4x_int8_8x` | 8× | 2,560 | 42/50 | 9/20 | 23/25 | 15/15 | 15/15 | 15/15 | 85.00% | 8.52 |
| `xmla_4keep_5x_int8_10x` | 10× | 2,048 | 39/50 | 9/20 | 23/25 | 13/15 | 10/15 | 11/15 | 75.00% | 8.67 |
| `xmla_5keep_5.3x_int8_10.7x` | 10.67× | 1,920 | 41/50 | 10/20 | 23/25 | 13/15 | 15/15 | 15/15 | 83.57% | 8.49 |
| `xmla_5keep_4x_int4_16x` | 16× | 1,280 | 40/50 | 9/20 | 23/25 | 15/15 | 13/15 | 15/15 | 82.14% | 8.60 |
| `xmla_4keep_8x_int8_16x` | 16× | 1,280 | 37/50 | 7/20 | 23/25 | 8/15 | 7/15 | 7/15 | 63.57% | 8.32 |

At the same nominal **16×** budget, five-anchor INT4 X-MLA, including L35, reached **43/45** across the three buckets (**15/15** in the longest bucket). Four-anchor INT8 X-MLA, without L35, reached **22/45** (**7/15** in the longest bucket). Anchor placement, ranks and quantization all changed, so this is a configuration comparison. The link to Part I is specific to depth. On math prompts, the **L35 MLP→Stream 0** mean write gate was **0.9988**, while L35 attention chiefly wrote to Stream 2. A local late-depth anchor could preserve information downstream of changing stream routing. The runs do not isolate Stream 0 as the retrieval mechanism. Run 10a’s four-anchor sharing configuration without L35 still passed all NIAH probes, and changing its anchor set to include L35 lowered aggregate accuracy on that battery. [Run 9 summary](results/run9_longctx_kv/summary.json) · [Run 10a summary](results/run10_ultra_kv/summary.json) · [Part I wiring capture](results/run7_wiring/wiring_diagram.json)

### Run 10a · 8k, 16k and 32k NIAH buckets

The nominal buckets averaged **8,432**, **16,430** and **31,432** raw-prompt tokens, with **10 probes per bucket**, alongside **50 GSM8K**, **20 MBPP** and **25 Trivia** prompts. The self-contained baseline **Reply PPL was 1.1769 (1.177 rounded)**. Five-anchor INT4 KV sharing gives the stronger quality point among the evaluated five-anchor INT4 settings. Five-anchor INT4 X-MLA saves more cache bytes, with a larger math and aggregate hit on this small battery. Both passed **30/30 NIAH**. [Run 10a summary](results/run10_ultra_kv/summary.json) · [Evaluation rows](results/run10_ultra_kv/rows.jsonl)

| Configuration | Nominal KV | B/token | GSM8K | MBPP | Trivia | 8k | 16k | 32k | Overall | Coherence | Reply NLL | ΔNLL | Reply PPL | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1× | 20,480 | 48/50 | 11/20 | 23/25 | 10/10 | 10/10 | 10/10 | 89.6% | 8.80 | 0.16288 | +0.00000 | 1.1769 | 1.0000 |
| `kv_quant_int4_4x` | 4× | 5,120 | 47/50 | 9/20 | 23/25 | 10/10 | 10/10 | 10/10 | 87.2% | 8.85 | 0.18909 | +0.02621 | 1.2082 | 1.0266 |
| `kv_share_5keep_int4_8x` | 8× | 2,560 | 44/50 | 10/20 | 23/25 | 10/10 | 10/10 | 10/10 | 85.6% | 8.70 | 0.42497 | +0.26209 | 1.5295 | 1.2996 |
| `kv_share_4keep_int4_10x` | 10× | 2,048 | 43/50 | 9/20 | 23/25 | 10/10 | 10/10 | 10/10 | 84.0% | 8.75 | 0.48395 | +0.32107 | 1.6225 | 1.3786 |
| `kv_share_4keep_w35_int4_10x` | 10× | 2,048 | 35/50 | 9/20 | 23/25 | 10/10 | 10/10 | 10/10 | 77.6% | 8.72 | 0.77211 | +0.60923 | 2.1643 | 1.8390 |
| `xmla_5keep_4x_int8_8x` | 8× | 2,560 | 42/50 | 9/20 | 23/25 | 10/10 | 10/10 | 10/10 | 83.2% | 8.59 | 0.58451 | +0.42163 | 1.7941 | 1.5244 |
| `xmla_5keep_5.3x_int8_10.7x` | 10.67× | 1,920 | 41/50 | 9/20 | 23/25 | 9/10 | 10/10 | 10/10 | 81.6% | 8.60 | 0.66276 | +0.49988 | 1.9401 | 1.6485 |
| `xmla_5keep_4x_int4_16x` | 16× | 1,280 | 41/50 | 9/20 | 23/25 | 10/10 | 10/10 | 10/10 | 82.4% | 8.59 | 0.58792 | +0.42504 | 1.8002 | 1.5296 |
| `xmla_5keep_5.3x_int4_21.3x` | 21.33× | 960 | 41/50 | 7/20 | 22/25 | 10/10 | 9/10 | 9/10 | 78.4% | 8.66 | 0.66536 | +0.50248 | 1.9452 | 1.6528 |
| `prune37_kvquant_int4_5x` | 5× | 4,096 | 46/50 | 12/20 | 23/25 | 10/10 | 10/10 | 10/10 | 88.8% | 8.87 | 0.51593 | +0.35305 | 1.6752 | 1.4234 |
| `prune37_kvshare4_int4_10x` | 10× | 2,048 | 41/50 | 11/20 | 23/25 | 6/10 | 7/10 | 6/10 | 75.2% | 8.67 | 0.62965 | +0.46677 | 1.8770 | 1.5949 |

![KV Figure 1](figures/kv_fig1_pareto.svg)

## 4. Forty-layer pruning and joint pruning with KV compression (Runs 8, 9 and 10a)

The single-skip hook returns the layer input state and preserved upstream block-output and injection state in place of the block’s output. The module still executes. The scan tests **10 math**, **10 Trivia** and **10 copy_kv** items per layer, with all baseline items passing. **18/40** layers retained **100%** mini accuracy when bypassed individually. **L0** was catastrophic at **2/30** overall. Bypassing **L1** reduced math to **7/10**, with both other mini tasks at **10/10**. Per-layer embedding (PLE) or n-gram handling is a hypothesis for early-layer sensitivity. The saved intervention bypasses the entire block and provides no PLE-specific ablation. The table includes the archived ΔNLL as a diagnostic of the original ranking, with the scoring issue described in Section 6. [Run 8 single-layer scan](results/run8_prune/single_layer_scan.json) · [Pruning hooks](qwen_modal.py)

| Layer | Attention | Math | Trivia | Copy KV | Mini avg. | Mixed-text NLL | ΔNLL | Mixed-text PPL | PPL ratio | Distinct-4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | DeltaNet | 20% | 0% | 0% | 6.7% | 13.11964 | +7.39715 | 498,640.2480 | 1631.3314 | 1.000 |
| L1 | DeltaNet | 70% | 100% | 100% | 90.0% | 5.77580 | +0.05331 | 322.4010 | 1.0548 | 0.992 |
| L2 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.62096 | -0.10153 | 276.1540 | 0.9035 | 0.997 |
| L3 | QSA | 100% | 100% | 100% | 100.0% | 5.70559 | -0.01690 | 300.5424 | 0.9832 | 0.990 |
| L4 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.62257 | -0.09992 | 276.6006 | 0.9049 | 0.990 |
| L5 | DeltaNet | 80% | 100% | 100% | 93.3% | 5.63016 | -0.09233 | 278.7071 | 0.9118 | 0.994 |
| L6 | DeltaNet | 90% | 100% | 100% | 96.7% | 5.61986 | -0.10263 | 275.8512 | 0.9025 | 0.999 |
| L7 | QSA | 100% | 100% | 100% | 100.0% | 5.70472 | -0.01777 | 300.2800 | 0.9824 | 0.991 |
| L8 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.68731 | -0.03518 | 295.0996 | 0.9654 | 0.995 |
| L9 | DeltaNet | 90% | 100% | 100% | 96.7% | 5.70496 | -0.01753 | 300.3525 | 0.9826 | 0.997 |
| L10 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.74572 | +0.02323 | 312.8478 | 1.0235 | 0.993 |
| L11 | QSA | 100% | 100% | 100% | 100.0% | 5.79792 | +0.07543 | 329.6121 | 1.0783 | 0.996 |
| L12 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.55266 | -0.16983 | 257.9234 | 0.8438 | 0.997 |
| L13 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.67217 | -0.05032 | 290.6639 | 0.9509 | 0.995 |
| L14 | DeltaNet | 70% | 100% | 100% | 90.0% | 5.36382 | -0.35867 | 213.5395 | 0.6986 | 0.985 |
| L15 | QSA | 70% | 100% | 100% | 90.0% | 5.58658 | -0.13591 | 266.8222 | 0.8729 | 0.986 |
| L16 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.85311 | +0.13062 | 348.3170 | 1.1395 | 0.995 |
| L17 | DeltaNet | 90% | 100% | 100% | 96.7% | 5.60760 | -0.11489 | 272.4890 | 0.8915 | 0.991 |
| L18 | DeltaNet | 90% | 100% | 100% | 96.7% | 5.79787 | +0.07538 | 329.5962 | 1.0783 | 0.996 |
| L19 | QSA | 90% | 100% | 100% | 96.7% | 5.71796 | -0.00453 | 304.2843 | 0.9955 | 0.995 |
| L20 | DeltaNet | 80% | 100% | 100% | 93.3% | 5.93729 | +0.21480 | 378.9062 | 1.2396 | 0.996 |
| L21 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.85348 | +0.13099 | 348.4465 | 1.1400 | 0.995 |
| L22 | DeltaNet | 90% | 100% | 100% | 96.7% | 5.53826 | -0.18423 | 254.2347 | 0.8317 | 0.996 |
| L23 | QSA | 100% | 100% | 100% | 100.0% | 5.57358 | -0.14891 | 263.3744 | 0.8616 | 0.996 |
| L24 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.98474 | +0.26225 | 397.3179 | 1.2998 | 0.995 |
| L25 | DeltaNet | 100% | 100% | 70% | 90.0% | 5.37742 | -0.34507 | 216.4635 | 0.7082 | 0.994 |
| L26 | DeltaNet | 90% | 90% | 100% | 93.3% | 5.75161 | +0.02912 | 314.6981 | 1.0296 | 0.995 |
| L27 | QSA | 80% | 100% | 100% | 93.3% | 5.98601 | +0.26352 | 397.8245 | 1.3015 | 0.995 |
| L28 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.89279 | +0.17030 | 362.4165 | 1.1857 | 0.997 |
| L29 | DeltaNet | 90% | 100% | 100% | 96.7% | 5.60891 | -0.11358 | 272.8457 | 0.8926 | 0.990 |
| L30 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.77719 | +0.05470 | 322.8501 | 1.0562 | 0.995 |
| L31 | QSA | 50% | 100% | 100% | 83.3% | 5.77351 | +0.05102 | 321.6635 | 1.0523 | 0.990 |
| L32 | DeltaNet | 100% | 90% | 100% | 96.7% | 5.85170 | +0.12921 | 347.8259 | 1.1379 | 0.993 |
| L33 | DeltaNet | 70% | 90% | 100% | 86.7% | 5.55329 | -0.16920 | 258.0848 | 0.8443 | 0.984 |
| L34 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.54438 | -0.17811 | 255.7959 | 0.8369 | 0.998 |
| L35 | QSA | 100% | 100% | 100% | 100.0% | 5.69327 | -0.02922 | 296.8639 | 0.9712 | 0.994 |
| L36 | DeltaNet | 100% | 90% | 100% | 96.7% | 5.91290 | +0.19041 | 369.7775 | 1.2097 | 0.978 |
| L37 | DeltaNet | 100% | 100% | 100% | 100.0% | 5.50151 | -0.22098 | 245.0614 | 0.8017 | 0.886 |
| L38 | DeltaNet | 70% | 80% | 100% | 83.3% | 5.69783 | -0.02466 | 298.2202 | 0.9756 | 0.995 |
| L39 | QSA | 100% | 100% | 40% | 80.0% | 6.69243 | +0.96994 | 806.2820 | 2.6378 | 0.991 |

Individually tolerable skips compound. Run 8’s scan ranked **L14+L25** least costly by its mixed-text ΔNLL. Bypassing both left **64.4%** aggregate accuracy against the pruning run’s **96.7%** baseline. Its top two indexed blocks from that ranking were **L23+L15**, which gave **86.7%**. Run 9’s zero-token PPL ranks tied, and the stable sort made its selected full-attention pair **L3+L7**. That pair is supported by the subsequent task results. [Run 8 pruning summary](results/run8_prune/summary.json) · [Run 9 joint summary](results/run9_joint/summary.json)

| Run 9 configuration | Bypassed layers | Nominal KV | B/token | GSM8K | MBPP | Trivia | Long KV | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | — | 1× | 20,480 | 46/50 | 11/20 | 23/25 | 20/20 | 86.96% |
| `prune_all2` | L1, L2 | 1× | 20,480 | 44/50 | 7/20 | 22/25 | 20/20 | 80.87% |
| `prune_lin4_only` | L1, L2, L4, L5 | 1× | 20,480 | 0/50 | 0/20 | 1/25 | 5/20 | 5.22% |
| `prune_full2_only` | L3, L7 | 1.25× | 16,384 | 47/50 | 12/20 | 23/25 | 20/20 | 88.70% |
| `prune_full2+xmla4_5x` | L3, L7 | 5× | 4,096 | 32/50 | 10/20 | 23/25 | 20/20 | 73.91% |
| `prune_full2+xmla4_int8_10x` | L3, L7 | 10× | 2,048 | 36/50 | 8/20 | 23/25 | 19/20 | 74.78% |
| `prune_full4_only` | L3, L7, L11, L15 | 1.67× | 12,288 | 27/50 | 6/20 | 23/25 | 4/20 | 52.17% |
| `prune_full4+xmla3_6.7x` | L3, L7, L11, L15 | 6.67× | 3,072 | 18/50 | 7/20 | 22/25 | 5/20 | 45.22% |

`prune_full2_only` improved Run 9’s observed microaverage from **87.0% to 88.7%** and reduced nominal native K/V by **20%**. In Run 10a, bypass plus INT4 quantization of the remaining layers (`prune37_kvquant_int4_5x`) scored **88.8% vs 89.6%**, with **12/20** MBPP passes, **30/30** NIAH across all three buckets and **10/10** in the longest bucket. This is a near-baseline task result, with **5%** of blocks eligible for removal. Reply PPL increased from **1.1769 to 1.6752**. The **5×** KV ratio excludes scales, and the archived `pct_weights_pruned` field is calculated from layer count. [Run 9 joint summary](results/run9_joint/summary.json) · [Run 10a summary](results/run10_ultra_kv/summary.json) · [Harness](qwen_modal.py)

When Run 9 refit four-anchor X-MLA on the bypassed model, the **10×** INT8 setting fell to **74.8%** and **19/20 long_kv**. Run 10a’s distinct **10×** prune-plus-INT4 **KV-sharing** setting scored **75.2%** with **19/30 NIAH**, versus **84.0%** and **30/30** for its unpruned four-anchor sharing configuration. These observations favor the lighter combination. They leave the contributions of pruning, anchor reassignment and reconstruction error entangled. [Run 9 joint summary](results/run9_joint/summary.json) · [Run 10a summary](results/run10_ultra_kv/summary.json)

![KV Figure 3](figures/kv_fig3_pruning.svg)

## 5. Physical packed memory and fused Triton INT4 Flash-Decoding (Runs 10b and 11)

### Packed cache sizes and live-model round trips

The Triton half-split layout uses one bf16 scale per **64** symmetric INT4 values. Values **0–31** of each group use the low nibbles of **32** consecutive `uint8` bytes, and values **32–63** use the high nibbles of those same bytes. Queries and output projections match the split layout. The kernel loads contiguous packed bytes and uses masks and shifts to form Tensor Core inputs, with zero nibble-interleaving shuffles. The layout supports coalesced **128-bit** vector loads. The archived source and summaries record no emitted instruction width. Run 10b’s live PyTorch packer uses adjacent nibbles, with the same payload and scale byte count. [Triton packing](triton_xmla_kv.py) · [PyTorch packing](qwen_modal.py)

Run 10b allocated real CUDA buffers before loading model weights. At each listed token count, the `torch.cuda.memory_allocated()` delta matches the tensor byte sum at logged precision. The table also shows Run 11’s *separate* RoPE cache tensor size at the largest shape. [Run 10b memory summary](results/run10_real_vram/summary.json) · [Run 11 RoPE summary](results/run11_rope_bench/summary.json)

| Allocated tokens | Native bf16 (GiB) | Native INT4 (GiB) | Five-anchor KV sharing INT4 (GiB) | Five-anchor X-MLA INT8 (GiB) | Five-anchor X-MLA INT4 (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0.0781 | 0.0208 | 0.0104 | 0.0098 | 0.0052 |
| 16,384 | 0.3125 | 0.0830 | 0.0415 | 0.0394 | 0.0208 |
| 32,768 | 0.6250 | 0.1660 | 0.0830 | 0.0787 | 0.0415 |
| 131,072 | 2.5000 | 0.6641 | 0.3320 | 0.3149 | 0.1660 |
| 524,288 | 10.0000 | 2.6562 | 1.3281 | 1.2598 | 0.6641 |
| 1,048,576 | 20.0000 | 5.3125 | 2.6562 | 2.5195 | 1.3281 |

| Cache format | B/token incl. scales | Compression | GiB at 1,048,576 tokens | 32k sequences in 24 GiB |
| --- | ---: | ---: | ---: | ---: |
| Native bf16 | 20,480 | 1.00× | 20.0000 | 38 |
| Native INT4 | 5,440 | 3.76× | 5.3125 | 144 |
| Five-anchor KV sharing INT4 | 2,720 | 7.53× | 2.6562 | 289 |
| Five-anchor X-MLA INT8 | 2,580 | 7.94× | 2.5195 | 304 |
| Decoupled-RoPE X-MLA INT4 | 2,040 | 10.04× | 1.992 | 385 |
| Five-anchor X-MLA INT4 | 1,360 | 15.06× | 1.3281 | 578 |

A **24 GiB** KV-only budget fits **38 → 289 / 385 / 578** concurrent **32k** caches for native bf16, five-anchor INT4 sharing, decoupled-RoPE X-MLA and latent-only INT4 X-MLA, respectively. These are capacity estimates using whole sequences of **32,768 tokens**, omitting paging, scratch, model state and scheduling overhead. The RoPE estimate is calculated from **2,040 B/token**, and its **1.992 GiB** is the summed size of the packed tensors at the largest benchmark shape. The other reported cache sizes come from the allocator experiment. [Run 10b memory summary](results/run10_real_vram/summary.json) · [Run 11 RoPE summary](results/run11_rope_bench/summary.json)

On the live checkpoint, the projection hooks really packed `uint8` INT4 or `int8` tensors and immediately unpacked them before attention. The reference comparison with fake quantization on sampled tensors logged absolute max differences of **0.011719 (INT4)** and **0.007690 (INT8)** with bf16 scales. The live runs verify model behavior through the pack/unpack path. The allocation sweep separately verifies the prospective resident footprint. The fitted adapter bundle on disk is **50.15 MiB**. [Run 10b memory summary](results/run10_real_vram/summary.json) · [Portable adapter bundle](results/run10_real_vram/xmla_qwen4_adapters.pt) · [Harness](qwen_modal.py)

| Run 10b live configuration | Packed-format ratio | Math | Long KV |
| --- | ---: | ---: | ---: |
| `baseline` | 1.00× | 24/25 | 20/20 |
| `kv_share_5keep_int4_8x` | 7.53× | 23/25 | 20/20 |
| `xmla_5keep_4x_int8_8x` | 7.94× | 21/25 | 20/20 |
| `xmla_5keep_4x_int4_16x` | 15.06× | 21/25 | 20/20 |

### Fused attention

The core kernels fuse packed-tile loads and dequantization with Tensor Core dot products and online softmax. Split-K partitions the sequence and combines partial outputs by their log-sum-exp weights. The wrappers reuse scratch and may use additional PyTorch operations for reduction or output projection. [Triton implementation](triton_xmla_kv.py)

| Kernel entry point | What it computes |
| --- | --- |
| `triton_int4_gqa_decode` | Full-width INT4 grouped-query attention per layer. |
| `triton_kvshare_paired_int4_decode` | Native-width anchor attention and a downstream consumer over the same packed K/V tile. The downstream score and output use absorbed maps. |
| `triton_xmla_paired_int4_decode` | A shared **256-dim K** latent plus **256-dim V** latent serves the **32 query heads** of a layer pair in one tile traversal. Inputs are already absorbed. The benchmark has no separate rotary key term. |
| `triton_xmla_rope_paired_int4_decode` | Production-exact partial-RoPE geometry. A block-diagonal query layout assigns **four groups of eight query heads** to the corresponding **four KV heads** across the pair. It sums the absorbed NoPE and **64-dim** rotary logits before softmax. |

For the RoPE kernel, the pair stores **272 B/token** of shared K/V latents and **136 B/token** of INT4 post-RoPE key payload and scales across both layers. This gives **408 B/token per pair × 5 = 2,040 B/token**, or **10.04×** using exact byte counts. All reported checks achieved cosine similarity **≥ 0.999993** against an FP32 implementation consuming the *same* unpacked INT4 inputs. These comparisons measure arithmetic agreement within the quantized representation. [Triton implementation](triton_xmla_kv.py) · [Run 11 latent-only benchmarks](results/run11_triton_bench/summary.json) · [Run 11 RoPE benchmarks](results/run11_rope_bench/summary.json)

| Kernel | B | S | Compared output | Cosine similarity | Max abs. error |
| --- | ---: | ---: | --- | ---: | ---: |
| `triton_int4_gqa_decode` | 1 | 137 | Kernel output | 0.999996 | 0.00055 |
| `triton_int4_gqa_decode` | 1 | 4,096 | Kernel output | 0.999996 | 0.00010 |
| `triton_int4_gqa_decode` | 4 | 2,048 | Kernel output | 0.999996 | 0.00017 |
| `triton_xmla_paired_int4_decode` | 1 | 137 | Kernel output | 0.999993 | 0.00081 |
| `triton_xmla_paired_int4_decode` | 1 | 4,096 | Kernel output | 0.999993 | 0.00013 |
| `triton_xmla_paired_int4_decode` | 4 | 2,048 | Kernel output | 0.999993 | 0.00020 |
| `triton_kvshare_paired_int4_decode` | 1 | 137 | Anchor output | 0.999997 | 0.00059 |
| `triton_kvshare_paired_int4_decode` | 1 | 137 | Downstream latent output | 0.999996 | 0.00057 |
| `triton_kvshare_paired_int4_decode` | 1 | 4,096 | Anchor output | 0.999996 | 0.00012 |
| `triton_kvshare_paired_int4_decode` | 1 | 4,096 | Downstream latent output | 0.999997 | 0.00011 |
| `triton_xmla_rope_paired_int4_decode` | 1 | 137 | Kernel output | 0.999993 | 0.00061 |
| `triton_xmla_rope_paired_int4_decode` | 1 | 4,096 | Kernel output | 0.999993 | 0.00011 |
| `triton_xmla_rope_paired_int4_decode` | 4 | 2,048 | Kernel output | 0.999993 | 0.00024 |

### RTX PRO 6000 Blackwell latency

Each row times an attention-only workload corresponding to the **10** full-attention layers, with synthetic buffers and prebuilt queries. CUDA events bracket **30** iterations after **8** warmups. The baseline calls `torch.nn.functional.scaled_dot_product_attention(..., enable_gqa=True)` with bf16 tensors and automatic backend selection. The logs do not record a forced or profiled FlashAttention backend. Speedups are relative to the baseline of the same run. [Benchmark harness](qwen_modal.py) · [Run 11 latent-only benchmarks](results/run11_triton_bench/summary.json) · [Run 11 RoPE benchmarks](results/run11_rope_bench/summary.json)

| B | S | B × S | bf16 ms | INT4 GQA ms | Speedup | KV sharing ms | Speedup | Latent-only X-MLA ms | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 4,096 | 0.256 | 0.993 | 0.26× | 2.456 | 0.10× | 0.846 | 0.30× |
| 1 | 16,384 | 16,384 | 0.532 | 0.989 | 0.54× | 2.709 | 0.20× | 0.894 | 0.60× |
| 1 | 32,768 | 32,768 | 0.760 | 0.995 | 0.76× | 2.555 | 0.30× | 0.832 | 0.91× |
| 1 | 65,536 | 65,536 | 1.218 | 0.996 | 1.22× | 2.542 | 0.48× | 0.836 | 1.46× |
| 1 | 131,072 | 131,072 | 2.173 | 1.525 | 1.42× | 3.220 | 0.67× | 0.841 | 2.58× |
| 1 | 262,144 | 262,144 | 4.119 | 2.823 | 1.46× | 6.143 | 0.67× | 0.995 | 4.14× |
| 8 | 16,384 | 131,072 | 1.902 | 1.488 | 1.28× | 3.433 | 0.55× | 0.982 | 1.94× |
| 8 | 32,768 | 262,144 | 3.714 | 2.767 | 1.34× | 6.375 | 0.58× | 1.052 | 3.53× |
| 8 | 65,536 | 524,288 | 7.202 | 5.288 | 1.36× | 12.095 | 0.60× | 1.989 | 3.62× |
| 32 | 16,384 | 524,288 | 7.140 | 5.269 | 1.36× | 12.061 | 0.59× | 1.963 | 3.64× |
| 32 | 32,768 | 1,048,576 | 14.111 | 10.350 | 1.36× | 23.633 | 0.60× | 3.736 | 3.78× |

| B | S | B × S | bf16 ms | Decoupled RoPE ms | Speedup | bf16 KV GiB | RoPE KV GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 4,096 | 0.202 | 0.477 | 0.42× | 0.078 | 0.008 |
| 1 | 16,384 | 16,384 | 0.525 | 0.500 | 1.05× | 0.312 | 0.031 |
| 1 | 32,768 | 32,768 | 0.747 | 0.478 | 1.56× | 0.625 | 0.062 |
| 1 | 65,536 | 65,536 | 1.210 | 0.473 | 2.56× | 1.250 | 0.125 |
| 1 | 131,072 | 131,072 | 2.164 | 0.740 | 2.92× | 2.500 | 0.249 |
| 1 | 262,144 | 262,144 | 4.115 | 1.380 | 2.98× | 5.000 | 0.498 |
| 8 | 16,384 | 131,072 | 1.904 | 0.797 | 2.39× | 2.500 | 0.249 |
| 8 | 32,768 | 262,144 | 3.712 | 1.478 | 2.51× | 5.000 | 0.498 |
| 8 | 65,536 | 524,288 | 7.203 | 2.839 | 2.54× | 10.000 | 0.996 |
| 32 | 16,384 | 524,288 | 7.140 | 2.835 | 2.52× | 10.000 | 0.996 |
| 32 | 32,768 | 1,048,576 | 14.116 | 5.406 | 2.61× | 20.000 | 1.992 |

Run 10b provides the earlier unpack-and-compute PyTorch reference. Its settings use separate measurements and include explicit rotary-key projection in the absorbed X-MLA path.

| B | S | Native bf16 ms | PyTorch INT4 sharing ms | PyTorch absorbed X-MLA ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 0.200 | 0.624 | 1.701 |
| 1 | 16,384 | 0.524 | 1.821 | 1.703 |
| 1 | 32,768 | 0.746 | 4.176 | 2.120 |
| 1 | 65,536 | 1.206 | 9.041 | 5.652 |
| 8 | 16,384 | 1.897 | 19.278 | 22.578 |
| 8 | 32,768 | 3.704 | 39.909 | 46.787 |

At **B=1, S=262,144**, the **15.06×** latent-only kernel took **0.995 ms vs 4.119 ms (4.14×)**. The **10.04×** decoupled-RoPE kernel took **1.380 ms vs 4.115 ms (2.98×)**. At **B=32, S=32,768** (**1,048,576 batched tokens**), the respective speedups were **3.78×** and **2.61×**. Run 10b’s PyTorch path was slower despite smaller buffers. At **B=8, S=32,768**, it took **46.787 ms vs 3.704 ms**, a **12.6× slowdown**. At that same shape, Run 11’s latent-only fused path took **1.052 ms vs 3.714 ms (3.53× faster)**. The PyTorch path includes explicit rotary-key projection and uses a different attention computation from the latent-only Triton path. [Run 10b memory summary](results/run10_real_vram/summary.json) · [Run 11 latent-only benchmarks](results/run11_triton_bench/summary.json) · [Run 11 RoPE benchmarks](results/run11_rope_bench/summary.json)

![KV Figure 4](figures/kv_fig4_triton_speedup.svg)

## 6. Limitations & engineering caveats

- **Attention latency and serving throughput.** At short context the rest of the decoder still pays for MoE and DeltaNet. Run 11’s latent-only path took **0.832–0.894 ms** at **B=1, S≤32k**, consistent with launch and wrapper overhead at those shapes. CUDA Graphs are a candidate for reducing launch overhead. The archived runs did not test graph replay or establish how much of the floor it would remove.
- **Causality and vLLM integration.** The paired kernels receive both layers’ queries in advance. In ordinary autoregressive execution the downstream query depends on intervening layer outputs, so both queries are unavailable at the start of the anchor attention step for the same sequence. The microbenchmarks traverse dense synthetic caches over the full sequence and omit QSA selection. Realizing a single traversal per pair in a runtime requires a schedule that respects query dependencies, along with paged-cache writes and reads, QSA token selection, key normalization and RoPE, and vLLM PagedAttention integration. The decoupled-RoPE kernel matches the geometry on synthetic inputs and has no end-to-end run with the saved adapters. The NIAH result belongs to the live hook experiment, at the tested context lengths.
- **Perplexity accounting.** The Run 8 baseline **305.6646** came from **848** tokens of mixed text scored from the start of each formatted passage. The reply loader checks the key `dataset`, while the local Step 1 archive uses `set`. Prompt and template tokens enter the score. Run 9’s reply scorer depends on an external reply archive and both summaries returned **PPL 1.0 with zero documents and zero tokens**. Those zeros also invalidate its joint run’s PPL ranking as an importance measure. Run 10a constructs the corpus within the job by generating baseline replies, then teacher-forces those same replies and scores only the assistant segment. Its baseline covers **5,392 tokens across 30 documents**. This measures deviation on baseline-generated replies. An independent natural-text perplexity benchmark would answer a different question. [Run 8 diagnostics](results/run8_kv/run8_kv/kv_diagnostics.json) · [Step 1 rows](results/step1_rows.jsonl) · [Run 9 long-context summary](results/run9_longctx_kv/summary.json) · [Run 9 joint summary](results/run9_joint/summary.json) · [Run 10a summary](results/run10_ultra_kv/summary.json) · [Scorers](qwen_modal.py)
- **Scope of the quality evidence.** The task runs use a single checkpoint, greedy decoding and `enable_thinking=False`. Synthetic passkey retrieval probes one narrow long-context capability. The task counts describe these exact subsets and do not establish unchanged quality across workloads, prompts or models.

For the residual-stream analysis and its evidence trail, see [Part I report](report.md) · [Part I audit](audit.md) · [Interactive explorer](explorer.html).

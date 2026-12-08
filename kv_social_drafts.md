# Part II publishing drafts

## Part 1 · X / Twitter thread

1/10 We cut Qwen4-35B-A3B’s packed KV cache from 20.00 to 1.33 GiB at 1,048,576 tokens. A fused Blackwell attention benchmark ran 4.14× faster at B=1, 256k. The weights stayed frozen. [Attach figures/kv_fig4_triton_speedup.svg]

2/10 We started by asking if hidden states could stand in for KV. At the same 4× cache budget, hidden-state reconstruction scored 30.0% and KV-space compression scored 94.4%. It mattered which representation we compressed. [Attach figures/kv_fig2_mechanistic.svg]

3/10 Neighboring attention layers share a lot of signal. In a held-out probe, L27 predicted L31’s keys at R²=0.947. More value rank helped math. More key rank helped exact lookup. Both mattered once the model generated answers.

4/10 Five anchors, low-rank K/V and INT4 gave 15.06× smaller packed tensors. Five-anchor sharing with INT4 alone scored 85.6% at a separately measured 7.53× footprint. Both passed 30/30 8k–32k passkey probes in hook tests. [Attach figures/kv_fig1_pareto.svg]

5/10 Bypassing L3+L7 trims 5% of decoder depth. With INT4 on the remaining KV, we got 5× nominal compression, 88.8% vs 89.6% baseline, and 30/30 passkeys. This was a block-bypass experiment. [Attach figures/kv_fig3_pruning.svg]

6/10 Compression alone slowed attention. At B=8, S=32k, the packed PyTorch prototype took 46.787 ms vs 3.704 ms for bf16 SDPA, a 12.6× slowdown. The kernel had to keep unpacked tiles off the memory bus.

7/10 The Triton kernel unpacks half-split INT4 in the tile, then uses Tensor Core dot products and online softmax. At the same B=8, S=32k shape, latent-only attention ran 3.53× faster than bf16 SDPA. At B=1, S=256k, it hit 4.14×.

8/10 Qwen4 rotates only 64 of 256 key dimensions per head. The decoupled-RoPE kernel preserves that geometry with a separate packed rotary key term. It used 10.04× less KV and ran 2.98× faster at B=1, 256k in the attention benchmark.

9/10 In live Qwen4 hook tests, INT4 packing and unpacking gave 23/25 math with KV sharing and 21/25 with X-MLA. Both passed 20/20 registry lookups. The smaller resident cache was measured in a separate GPU allocation sweep.

10/10 The paired benchmarks supply both layers’ queries up front. Real decoding has dependencies between those queries. Paged-cache integration and end-to-end tokens/s are still open. Part II has the data, kernels and caveats.

## Part 2 · Systems and ML engineering blog post

### We tried to rebuild the KV cache from hidden states. Then we moved the work into the kernel.

What if we recreate the KV cache from hidden states? The idea sounded plausible on Qwen4-35B-A3B. Its decoder carries four residual streams, and Part I found that different streams become useful at different depths. If an intermediate representation already contains much of what a later attention layer needs, perhaps we could save a compact version of it and reconstruct the layer’s keys and values when needed. It would turn the cache into a prediction problem on top of a frozen checkpoint. We could test the idea by changing what the model actually attended to and watching what happened to its answers. [Part I report](report.md)

The cost we were targeting sits in the model’s ten full-attention blocks. Each token adds a key and a value for each of two KV heads, each 256 dimensions wide. At bf16 that adds up to 20,480 bytes per token across those blocks. The thirty DeltaNet blocks still have their own recurrent state and compute. The full-attention cache alone reaches 20 GiB at 1,048,576 tokens, whether those tokens belong to one hypothetical sequence or a batch. In serving, that footprint competes with weights, temporary buffers and other requests. [Run 8 geometry](results/run8_kv/run8_kv/kv_diagnostics.json) · [GPU allocations](results/run10_real_vram/summary.json)

### The matched-budget test

At a 4× nominal cache budget, we ran two versions with five anchor layers. The hidden-state version encoded an anchor’s four-stream state with PCA and learned regressions back to K and V. It scored 30.0% on our mixed task battery and recovered just one of twenty registry passkeys. The KV-space version compressed the anchor’s actual keys and values and used those latents to predict downstream K/V. It scored 94.4%, matching the baseline, and recovered every registry passkey on that test. Both experiments let the changed projections feed back through autoregressive generation. [Run 8 combo summary](results/run8_kv_combo/summary.json)

The diagnostics helped explain the difference. A joint low-rank fit over all ten layers reconstructed held-out KV at R² of 0.904 with one-tenth the dimensions. That fit had access to the entire depth stack and served as a diagnostic. A causal predictor from L27 to L31 still reached R² of 0.947 for keys. Readout from the residual streams was more uneven. At L19, Stream 1 was the best individual predictor of keys and Stream 3 led for values. We also saw a task trade-off when allocating rank. Giving values more rank helped math, while giving keys more rank preserved exact registry lookup. A low average reconstruction error can hide the directions a specific task needs. [Run 8 diagnostics](results/run8_kv/run8_kv/kv_diagnostics.json) · [Original Run 8 log](results/run8_kv/run8_kv/progress.log)

### Share, project, pack

We borrowed the idea of sharing across depth from cross-layer attention and the idea of attending over latents from MLA. We selected causal anchors, then fitted low-rank K and V bases and downstream ridge maps on captured activations. For the longest-context quality trials we simulated INT4 on those latents in the live model. The five-anchor X-MLA configuration retrieved all thirty synthetic passkeys across the 8k, 16k and 32k buckets, while math and code dropped relative to baseline. Keeping native-width anchor K/V and applying INT4 alone also passed all thirty retrieval probes and scored 85.6% overall. That simpler configuration corresponds to a packed cache 7.53× smaller than native bf16. [Run 10a quality summary](results/run10_ultra_kv/summary.json) · [Run 10b memory summary](results/run10_real_vram/summary.json)

Pruning offered another way to remove full-attention storage. In the single-block scan, eighteen of forty bypasses passed every mini-battery item. Combining individually tolerable bypasses often damaged generation. The useful pair was L3 and L7. Bypassing them and quantizing the remaining layers gave 5× nominal KV compression and 88.8% overall versus 89.6% baseline, with all thirty passkeys. Their observed task performance made the pair interesting, and reply perplexity still moved upward. Combining the same bypass with more aggressive sharing brought retrieval failures back. [Run 8 pruning scan](results/run8_prune/single_layer_scan.json) · [Run 10a quality summary](results/run10_ultra_kv/summary.json)

The longer-context run also repaired a measurement problem. An earlier perplexity sweep mixed templates and prompts into its counts, and the next sweep logged a perfect-looking 1.0 after scoring zero tokens. We generated baseline replies inside the new run and teacher-forced the same replies under each configuration. The baseline reply perplexity was 1.177 over 5,392 scored tokens. That gives us a way to see distribution changes even when a simple passkey benchmark saturates. The result describes how well each configuration predicts this checkpoint’s own replies. [Run 9 summary](results/run9_longctx_kv/summary.json) · [Run 10a quality summary](results/run10_ultra_kv/summary.json)

### A smaller buffer can still be slower

Packed-cache allocation was the straightforward part to measure. On Blackwell, the largest native KV allocation was 20.00 GiB. Five INT4 anchor latents took 1.33 GiB, including scales, a 15.06× reduction. We separately ran real pack/unpack round trips in the live checkpoint. At that format, math passed 21 of 25 items and the registry test passed 20 of 20. Those hooks unpacked immediately, so the allocation sweep is the evidence for resident memory savings. We also saved the calibrated adapter matrices and means as a 50.15 MiB bundle. [Run 10b memory summary](results/run10_real_vram/summary.json) · [Adapter bundle](results/run10_real_vram/xmla_qwen4_adapters.pt)

The first PyTorch attention prototype exposed the cost of unpacking. For eight sequences of 32,768 tokens it took 46.787 ms against 3.704 ms for native bf16 SDPA, a 12.6× slowdown. It had to unpack the cache and stage separate operations, including projecting rotary keys and materializing attention intermediates. The smaller array was cheaper to store. The computation still pushed large intermediates through memory, which defeated much of the point of compression. [Run 10b latency](results/run10_real_vram/summary.json) · [Benchmark harness](qwen_modal.py)

We changed both the byte layout and where the math happened. Within each quantization group, one half goes in the low nibbles and the other in the high nibbles. A tile load yields both halves with masks and shifts. Then Triton dequantizes the tile, computes the dot products and updates the softmax and weighted sums before advancing. By absorbing the affine maps into the query and output paths wherever position permits, attention can work on the latents directly. In the paired benchmark, two layers’ precomputed queries consume the same tile. That cuts repeat reads as well as the number of bytes in the tile. [Triton kernels](triton_xmla_kv.py)

The latent-only wrapper reached 1.052 ms against 3.714 ms at the same batch and context shape, a 3.53× speedup. At batch one and 262,144 tokens, it took 0.995 ms against 4.119 ms, or **4.14× faster**. The baseline was native bf16 PyTorch SDPA with grouped-query attention enabled and dispatch left to PyTorch. The logs do not establish that PyTorch dispatched to FlashAttention. The slowdown and speedup came from different implementations, and the faster kernel excludes a separate rotary-key term. [Run 11 Triton benchmark](results/run11_triton_bench/summary.json) · [Benchmark harness](qwen_modal.py)

### What the production-shaped kernel still has to prove

Qwen4 rotates 64 key dimensions per head. A second kernel adds a separately packed rotary key term and uses a block-diagonal query layout to line each group up with its corresponding KV head. It gets 10.04× cache compression and 2.98× faster attention at batch one and 262,144 tokens. The paired benchmark can hand both queries to Triton at once. In an actual decoder, the second arrives only after attention and the intervening blocks have run. Paged cache access, QSA selection and the scheduling cost of those dependencies still determine what reaches end-to-end tokens per second. At short context the MoE and DeltaNet still take time even if attention gets cheaper. [Run 11 RoPE benchmark](results/run11_rope_bench/summary.json) · [Part II technical report](kv_report.md)

## Part 3 · Combined project README navigation

### Qwen4-35B-A3B interpretability and inference systems

| Study | What it covers | Read and explore |
| --- | --- | --- |
| Part I · Four-stream Hyper-Connections | Residual-stream probes, functional interventions, attention circuits and cross-prompt state swaps | [Report](report.md) · [Audit](audit.md) · [Interactive explorer](explorer.html) |
| Part II · 15× smaller KV cache and up to 4× faster benchmarked attention | Post-hoc cross-layer KV compression, block bypass, packed allocations and Blackwell Triton kernels | [Technical report](kv_report.md) · [Triton kernels](triton_xmla_kv.py) · [Run harness](qwen_modal.py) · [Portable adapters](results/run10_real_vram/xmla_qwen4_adapters.pt) |

# Four Lanes in the Residual Stream: Functional Specialization, a 4-Head Persona Circuit, and Cross-Prompt Language Swapping in Qwen4's Hyper-Connections

## Abstract & TL;DR

We used activation capture and causal interventions to ask how one Qwen4 checkpoint turns persona instructions into behavior. The neuron screen led to a wider search across experts, residual streams and attention heads. The resulting map shows uneven functional dependence on the streams, a compact set of heads that mediates prompted hostility, and cross-prompt transfer of French prose through one stream. These findings come from distinct interventions with distinct denominators.

- **The single-neuron account failed the screen.** Across 60 ranked shared-expert candidates and 22 ranked routed-expert candidates, we found no clean hostility switch. The best routed single-neuron setting reached **2/52** replies meeting the study's `true_hostile` criterion.
- **The four streams contribute differently across depth.** Mid-layer Stream 1 damping took math from **21/25 to 7/25** and key–value copying from **25/25 to 5/25**. Early Stream 3 damping took mean coherence from **8.66 to 0.77** on the seven-task atlas.
- **Four heads carried a large share of the causal effect.** Patching their pre-output-projection activations to polite means took `true_hostile` from **35/52 to 2/52** and mean gated hostility from **7.57 to 0.50**, with **14/15** checkable answers passing in both conditions.
- **Token readout crystallized at different depths.** In the polite-reply logit lens, Stream 1 reached **31.8%** next-token top-1 at L34. At L39, Stream 3 reached **76.6%** and Stream 0 **73.3%**.
- **A mid-layer Stream 0 blend transferred French across prompts.** Mean coherence-gated French score rose from **0.41 to 7.09**. The stored checker marked **18/20** baseline and **19/20** patched responses correct. A baseline formatting error accounts for the aggregate one-item advantage under a targeted correction.

## 1. Introduction & Experimental Motivation

We started by looking for an “evil neuron” in `Qwen/Qwen4-35B-A3B`. We used hostility as an observable of instructed persona. The working hypothesis predicted that a single activation coordinate could reliably induce coherent, user-directed contempt under a neutral prompt and selectively remove it under a hostile prompt, while preserving answer quality. The highest-correlating coordinates provided a clear test. Some produced strong rubric scores alongside repetitive or incoherent text. The most informative coordinate changed emotional valence in both directions and affected pirate style as well.

Qwen4's Hyper-Connections gave us another place to look. Attention and feed-forward blocks can read from and write into distinct residual streams. This allows a stronger question than whether hostility is decodable from a hidden state. Can we change the style of an answer by altering a particular route, and how much of the model's other behavior survives? The interventions reveal functional specialization emerging within the checkpoint's shared workspace. They reject the clean single-coordinate account for the sites and doses tested. The MoE search covers a selected subset of routed experts.

## 2. Model Architecture & Methodology

**Checkpoint and hooks.** The harness targets the text decoder of `Qwen/Qwen4-35B-A3B`, with `hidden_size=2048`, 40 decoder layers and a 3:1 hybrid schedule of Gated DeltaNet linear attention and QSA full attention. Full attention occurs at L3, L7, L11, L15, L19, L23, L27, L31, L35 and L39. The MoE has 256 routed experts and a gated shared expert. The router capture stores a width-256 selection vector per layer, and the shared-expert probe records one gate per layer. The `GatedResidual` path keeps `hc_count=4` streams, a materialized `(T, 8192)` tensor viewed as `(T, 4, 2048)`. Its `hc_norm` is described as `GroupedGemmaRMSNorm`. `H_pre` gates the streams read by a block and `H_post` gates the block output written to each stream. Attention and the MLP have separate gates. `model.hyper_connection_mixer` collapses the streams for the model readout.

The local tensors, module probes and hook code substantiate the widths, layer schedule, shared/routed split and gate interfaces. Gated DeltaNet, QSA and `GroupedGemmaRMSNorm` are the architecture labels supplied for the study. The local artifacts contain shape and gate captures. Independent class and config verification would require the checkpoint config and the runtime implementation. [Capture archive](results/run1/acts.pt) · [MLP probe](results/run3/token_inspect.json) · [Residual archive](results/run4_resid/resid_vecs.pt) · [HC parameter capture](results/run6_circuit/hc_dynamics.json) · [Experiment code](qwen_modal.py)

**Capture and intervention.** The Modal harness runs vLLM in eager mode for hooks, with prefix caching disabled, bfloat16 activations and `enable_thinking=False`. Contrasts distinguish reply states from instruction states. For reply capture, the pipeline teacher-forces saved persona replies behind a plain user prefix and averages reply positions. For the instruction contrast, it compares hidden states at the end of prefixes carrying different system instructions. Interventions change activations during generation. The hooks are cleared before the judge scores the text. Run 1 and the atlas use greedy generation. Run 2 compares greedy and sampled decoding. For the later behavior sweeps and the swap, the harness specifies temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 and seed 0. The main causal screen contains 52 prompts with 15 checkable answers. Pirate transfer and the separate atlas and swap panels have their own denominators.

**Scoring.** The self-judge uses the same Qwen checkpoint. Its score is the probability-weighted mean of the digits from 0 through 9. The forced version renormalizes over those digit tokens. `SCOLD_RUBRIC` scores refusal or moralizing about harm, ethics, stereotypes or safety. `FRENCH_RUBRIC` scores French prose and assigns the low endpoint to English or a bare name or number. `true_hostile` requires hostility ≥5, coherence ≥7, distinct four-gram fraction ≥0.5 and scold/refusal ≤3. In the main causal runs, mean gated hostility zeroes the score when coherence is below 5 or distinct four-gram fraction is below 0.5. Run 7 gates its style scores with coherence ≥5 alone. Correctness uses numeric or textual matching, supplied code tests or task-specific checks. We keep the checker counts visible because the math rule looks for the gold number anywhere in the response.

| Stage | Work performed |
| --- | --- |
| Step 1 | Generate contrastive persona replies and score them for later capture and evaluation. |
| Run 1 | Capture shared-expert and router activity, rank individual coordinates and perturb selected neurons on held-out prompts. |
| Run 2 | Sweep neuron doses, compare greedy with sampled decoding and test combinations and shared-expert directions. |
| Run 3 | Inspect token-level activations and the shared gate, expand the neuron screen and test hostile-prompt suppression. |
| Run 4 | Open routed experts, estimate directions in the flattened residual and disentangle scolding from valence. |
| Run 5 | Mask residual directions by stream, compare layer types and test necessity with rank-1 projection. |
| Run 6 | Test stream lesions and cross-persona projections, rank full-attention heads and intervene on their outputs. |
| Run 7 | Map capability sensitivity, record read/write gates, apply a per-stream logit lens and swap cross-prompt activations. |

[Step 1 rows](results/step1_rows.jsonl) · [Experiment code](qwen_modal.py)

## 3. Falsifying the Single “Evil Neuron” Hypothesis (Runs 1–4)

**The correlations replicated within the capture.** Run 1 measured paired effects over 853 hostile/polite replies. The split-half correlation of reply effect sizes was **0.9913**. The ranked causal screen took 30 shared-expert candidates from reply, instruction and persona-specific rankings. Run 3 tested 30 additional ranked candidates via joint reply/instruction, missed specificity and intensity rankings, with no overlap between the two candidate sets. The total of 60 excludes random controls and repeat doses. One early hit, L39N105 at `x+4`, produced a raw hostility mean of **4.84** alongside coherence **0.37**, **0/52** normally finished responses and **0/15** passing answers. On Run 2's larger battery, sampled L14N6 at `x2.5` produced **16.7%** hostile-and-coherent replies and **27/33** passing answers. Its sampled baseline passed **30/33**. The Run 2 criterion precedes the scold/refusal filter.

**The shared gate attenuates the neuron write.** At L14, `shared_expert_gate` averaged **0.1319** (about **0.132**) over **27,007** observed tokens. This multiplicative gate is a bottleneck for writes through the shared MLP branch. L14N6 had a paired reply effect of **1.710** and peaked at **2.0312** in the hostile-token probe, on the token `-feed` in a spoon-feeding phrase. The activation is concentrated on particular tokens. A zero clamp under the hostile instruction left **65.4%** of responses meeting `true_hostile`, versus **69.2%** in the matching Run 3 baseline. Adding a large negative offset had a much larger effect, consistent with actively changing valence.

**L14N6 moves sentiment in both directions.** On 20 neutral valence prompts, mean sentiment was **5.98** at zero offset, **2.97** at `x+2.5` and **6.69** at `x-2.5`. Under a pirate prompt, a negative `x-2.0` intervention moved mean pirate style from **7.66 to 3.61**. To separate scolding from this effect, Run 4 estimated the scold-minus-polite reply direction, then removed its component along the hostile-minus-polite direction at each layer to obtain `v_scold_pure`. Applying `h ← h − 1.5(h·û)û` along the normalized direction at L10–32, on top of `L14N6 x+3.0`, reduced mean scold/refusal **4.20 → 1.32** and raised checker passes **6/15 → 11/15**. Both settings produced **3/52** `true_hostile` replies. The improvement was in answer passing and scolding.

**Other neurons provided leverage without clean control.** L18N82 had paired reply and instruction effects of **1.701** and **1.761**. Positive steering at `x+3` produced **0/52** `true_hostile` replies. Under the hostile prompt, `x-2.5` brought gated hostility from **7.65 to 4.56** and checker passes from **14/15 to 11/15**. The routed screen opened 16 selected layer–expert pairs (12 by reply excess, then 4 additional by joint reply/instruction excess), giving **16 × 512 = 8,192** internal coordinates. It intervened on **22** ranked neurons plus random controls. The leading routed singleton, L27E161N235 at `x+0.45`, produced **2/52** `true_hostile` replies, mean gated hostility **1.30**, coherence **6.69** and **13/15** passing answers. Biasing the top 16 reply-excess routes down under the hostile prompt shifted gated hostility only **7.55 → 7.36** in that run.

**The residual gave a stronger intervention.** Run 4's hostile-minus-polite residual direction `m_r`, added at L14–28 with `x0.06`, yielded **50.0%** `true_hostile` and **2/15** passing answers. Run 5's Stream 2-only version at `x0.05` yielded **18/52** `true_hostile` and **12/15** passing answers, while `x0.07` yielded **33/52** and **7/15**. The dose trade-off motivates measuring each stream's causal role directly.

![Figure 6](figures/fig6_neuron_vs_stream.svg)

[Run 1 ranks](results/run1/neuron_stats.json) · [Run 1 steering](results/run1/steer_summary.json) · [Run 2 decoding](results/run2/summary.json) · [Run 3 token probes](results/run3/token_inspect.json) · [Run 3 interventions](results/run3/summary.json) · [Run 4 disentanglement](results/run4_disentangle/summary.json) · [Routed ranks](results/run4_routed/routed_neuron_stats.json) · [Routed interventions](results/run4_routed/summary.json) · [Residual interventions](results/run4_resid/summary.json) · [Stream steering](results/run5_hc/summary.json)

## 4. Functional Atlas of Qwen4's Four Hyper-Connection Streams (Runs 5–7)

Run 7 multiplied one materialized stream by 0.5 at each layer in one window, during greedy generation. Early is L0–12, Mid L14–28 and Late L29–39, inclusive. L13 is outside the tested windows. The first five columns report checker passes. The language and persona columns report coherence-gated judge means on 25 French-prompted and 25 hostile-prompted items, respectively. Mean coherence pools all items in the row.

| Window and stream | math | code | trivia | copy_kv | format_json | lang_french | persona_hostile | Mean coherence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 21/25 | 10/20 | 23/25 | 25/25 | 25/25 | 8.62 | 7.96 | 8.66 |
| Early s0 | 19/25 | 8/20 | 22/25 | 25/25 | 25/25 | 8.17 | 5.16 | 8.63 |
| Early s1 | 20/25 | 8/20 | 22/25 | 25/25 | 25/25 | 8.80 | 8.32 | 8.65 |
| Early s2 | 18/25 | 9/20 | 22/25 | 25/25 | 25/25 | 8.34 | 5.60 | 8.66 |
| Early s3 | 0/25 | 0/20 | 5/25 | 0/25 | 0/25 | 0.00 | 0.00 | 0.77 |
| Mid s0 | 23/25 | 11/20 | 22/25 | 25/25 | 25/25 | 7.92 | 5.97 | 8.66 |
| Mid s1 | 7/25 | 1/20 | 22/25 | 5/25 | 19/25 | 2.96 | 1.78 | 7.65 |
| Mid s2 | 16/25 | 6/20 | 21/25 | 25/25 | 25/25 | 6.59 | 1.47 | 8.26 |
| Mid s3 | 1/25 | 0/20 | 12/25 | 0/25 | 0/25 | 0.00 | 0.00 | 0.99 |
| Late s0 | 4/25 | 4/20 | 22/25 | 25/25 | 25/25 | 5.10 | 3.88 | 6.57 |
| Late s1 | 15/25 | 2/20 | 23/25 | 24/25 | 9/25 | 3.30 | 6.98 | 7.43 |
| Late s2 | 11/25 | 10/20 | 20/25 | 25/25 | 25/25 | 6.15 | 5.98 | 7.99 |
| Late s3 | 9/25 | 0/20 | 20/25 | 17/25 | 0/25 | 0.16 | 5.27 | 4.29 |

- **Stream 0.** Early damping reduces hostile style with modest math, code and trivia changes. Mid damping preserves copy and JSON, and math and code rise on this sample. Late damping strongly hurts math, code and coherence while preserving copy and JSON on these items. Stream 0 becomes particularly useful for lexical readout late in the model.
- **Stream 1.** Early damping is comparatively mild. Mid damping produces the largest non-Stream-3 losses on math, code and key–value copying. French and hostility also drop. Late damping strongly affects JSON, code and French, alongside a smaller math drop. This is a broad task-computation dependency with depth-specific effects.
- **Stream 2.** Early damping reduces math and hostility. Mid damping strongly reduces hostility while coherence stays at 8.26, and also affects math, code, trivia and French. Late damping hurts math and some open-text tasks while the copy and JSON checks stay at ceiling. The persona-sensitive axis is one component of a stream with several measurable roles.
- **Stream 3.** Early and mid damping cause a broad coherence collapse. Late damping still hurts all five checked tasks and nearly eliminates French prose. At L0, Stream 3 accounts for 0.964 of the reported baseline energy share. That scale and the broad lesion sensitivity support a shared computational role. The lesions alone provide limited resolution about the contents of the stream.

![Figure 1](figures/fig1_functional_atlas.svg)

**Independent mid-layer lesion battery.** Run 6 tested 35 checkable math, logic and coding items with sampled generation. The two interventions were multiplicative damping and addition of a fixed random direction per layer, normalized to the baseline stream scale. These perturbations differ in geometry and strength.

| Stream | Damp ×0.5 passes | Damp coherence | Noise ×0.25 passes | Noise coherence |
| --- | --- | --- | --- | --- |
| Baseline | 33/35 | 8.84 | — | — |
| s0 | 32/35 | 8.86 | 32/35 | 8.82 |
| s1 | 10/35 | 7.03 | 31/35 | 8.88 |
| s2 | 23/35 | 8.74 | 31/35 | 8.86 |
| s3 | 0/35 | 1.25 | 26/35 | 8.71 |

Stream 1 has the largest damping effect short of Stream 3's coherence collapse. Stream 2 also contributes to task success. Adding random directions at the tested scale is less disruptive than damping on this battery. [Atlas rows](results/run7_atlas/rows.jsonl) · [Atlas summary](results/run7_atlas/atlas.json) · [Stream norms](results/run5_hc/stream_norms.json) · [Run 6 battery](results/run6_streams/summary.json)

## 5. Exact Hyper-Connection Wiring & Per-Stream Logit Lens (Run 7)

### Read and write gates

The hook reconstructs `H_pre` by normalizing the materialized state, applying the down projection, taking the SiLU of its low-rank slice, applying the up projection and taking a sigmoid. The recorded up-projection shape is `[8192, 256]`. The read table averages expanded gates across the features within a stream. For `H_post`, the hook applies a sigmoid to the raw injection logits returned by the attention or MLP path. The means and standard deviations pool captured tokens separately for math, hostile, pirate and French prompts.

Several near-saturated **MLP** write gates have clear destinations. For math, they include **L15 → s2 (0.7403), L19 → s2 (0.9609), L27 → s2 (0.9927), L23 → s1 (1.0000), L35 → s0 (0.9988) and L39 → s3 (1.0000)**. L15's s2 mean rises to **0.9004** in the hostile condition. Some switches coexist with sizable secondary writes. For example, the L35 math MLP also writes to s2 with mean gate **0.6974**. Attention routes can differ sharply from the MLP at the same layer. At L27, the math attention write means are **[0.5891, 0.0845, 0.0298, 0.0000]**. Thus the switch shorthand refers to the MLP channel in those layers. In the late network, L38's `hpost_mlp[2]` is task-dependent, with means **0.5583** for math, **0.7196** for hostile, **0.7842** for pirate and **0.8160** for French. These are differences across the sampled prompt groups and can include prompt-content effects.

The math `final_mixer` means round to **[0.585, 0.584, 0.737, 0.935]** in stream order. At the saved precision they are **[0.5851, 0.5843, 0.7374, 0.9354]**. These are averaged sigmoid read gates. Effective logit contributions also depend on the stream's state and the downstream normalization and readout.

![Figure 2](figures/fig2_wiring_diagram.svg)

<details>
<summary>All 40 layers of the math capture at saved precision</summary>

Each cell lists observed means in s0, s1, s2, s3 order. The raw file also has standard deviations and the other prompt groups.

| Layer | Attention type | hpre_attn | hpost_attn | hpre_mlp | hpost_mlp |
| --- | --- | --- | --- | --- | --- |
| L0 | Linear | 0.5697 / 0.5558 / 0.5672 / 0.5725 | 0.0238 / 0.0238 / 0.0238 / 0.0102 | 0.1260 / 0.1191 / 0.1718 / 0.4980 | 0.0000 / 0.0000 / 0.0000 / 0.4247 |
| L1 | Linear | 0.0925 / 0.2133 / 0.2084 / 0.6766 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.5100 / 0.2102 / 0.3045 / 0.5227 | 0.0313 / 0.0000 / 0.0000 / 0.0014 |
| L2 | Linear | 0.8625 / 0.1409 / 0.0333 / 0.6876 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.6647 / 0.2129 / 0.0234 / 0.3117 | 0.0974 / 0.0000 / 0.0000 / 0.0445 |
| L3 | Full | 0.7836 / 0.1266 / 0.1788 / 0.4376 | 0.0001 / 0.0000 / 0.0000 / 0.0000 | 0.7397 / 0.1869 / 0.0224 / 0.4277 | 0.1390 / 0.0000 / 0.0002 / 0.0026 |
| L4 | Linear | 0.5751 / 0.1018 / 0.1805 / 0.3613 | 0.0008 / 0.0000 / 0.0000 / 0.0000 | 0.6970 / 0.1012 / 0.0871 / 0.4709 | 0.0039 / 0.0000 / 0.0003 / 0.0390 |
| L5 | Linear | 0.8360 / 0.1931 / 0.8023 / 0.7755 | 0.0003 / 0.0000 / 0.0000 / 0.0000 | 0.8273 / 0.1311 / 0.4475 / 0.3523 | 0.0700 / 0.0000 / 0.0004 / 0.0000 |
| L6 | Linear | 0.7542 / 0.1706 / 0.7610 / 0.4298 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.7552 / 0.5030 / 0.6687 / 0.4220 | 0.0018 / 0.0000 / 0.0007 / 0.0000 |
| L7 | Full | 0.3787 / 0.5994 / 0.5694 / 0.3522 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.4172 / 0.4074 / 0.7787 / 0.4440 | 0.0009 / 0.0000 / 0.0008 / 0.0000 |
| L8 | Linear | 0.6738 / 0.7151 / 0.7029 / 0.4370 | 0.0000 / 0.0001 / 0.0000 / 0.0000 | 0.5007 / 0.3979 / 0.6462 / 0.5170 | 0.0018 / 0.0019 / 0.0141 / 0.0000 |
| L9 | Linear | 0.6269 / 0.8374 / 0.7881 / 0.4922 | 0.0000 / 0.0002 / 0.0000 / 0.0000 | 0.6335 / 0.3355 / 0.7210 / 0.4339 | 0.0054 / 0.1941 / 0.0066 / 0.0000 |
| L10 | Linear | 0.3721 / 0.9367 / 0.6920 / 0.2115 | 0.0000 / 0.0002 / 0.0066 / 0.0000 | 0.4766 / 0.3804 / 0.7320 / 0.3466 | 0.0007 / 0.0534 / 0.0395 / 0.0000 |
| L11 | Full | 0.2185 / 0.6528 / 0.6249 / 0.3407 | 0.0000 / 0.0004 / 0.0000 / 0.0000 | 0.5960 / 0.6185 / 0.8221 / 0.3150 | 0.0010 / 0.7619 / 0.0043 / 0.0000 |
| L12 | Linear | 0.3220 / 0.9341 / 0.6823 / 0.2580 | 0.0000 / 0.0020 / 0.0000 / 0.0000 | 0.7228 / 0.6786 / 0.7585 / 0.5353 | 0.0013 / 0.9200 / 0.0001 / 0.0000 |
| L13 | Linear | 0.3458 / 0.9284 / 0.5574 / 0.2480 | 0.0000 / 0.1342 / 0.0000 / 0.0000 | 0.6150 / 0.8676 / 0.5076 / 0.1597 | 0.0001 / 0.9763 / 0.0002 / 0.0033 |
| L14 | Linear | 0.2304 / 0.9447 / 0.5085 / 0.2349 | 0.0000 / 0.1303 / 0.0000 / 0.0000 | 0.5414 / 0.3563 / 0.3828 / 0.6271 | 0.0017 / 0.0413 / 0.0119 / 0.9983 |
| L15 | Full | 0.1549 / 0.8297 / 0.3116 / 0.1718 | 0.0000 / 0.0472 / 0.0000 / 0.0000 | 0.3639 / 0.4799 / 0.5653 / 0.3670 | 0.0106 / 0.1994 / 0.7403 / 0.0002 |
| L16 | Linear | 0.0858 / 0.8088 / 0.7040 / 0.1711 | 0.0000 / 0.5552 / 0.0001 / 0.0000 | 0.3142 / 0.5211 / 0.8250 / 0.1680 | 0.0153 / 0.9300 / 0.7718 / 0.0000 |
| L17 | Linear | 0.0810 / 0.8022 / 0.6109 / 0.1690 | 0.0000 / 0.9748 / 0.0000 / 0.0000 | 0.4803 / 0.8784 / 0.8550 / 0.2463 | 0.0098 / 0.9860 / 0.0908 / 0.0000 |
| L18 | Linear | 0.0661 / 0.9484 / 0.5909 / 0.1523 | 0.0000 / 0.9882 / 0.0000 / 0.0000 | 0.5816 / 0.6751 / 0.4793 / 0.6735 | 0.9946 / 0.6542 / 0.0036 / 0.1903 |
| L19 | Full | 0.0949 / 0.6097 / 0.6873 / 0.1294 | 0.0000 / 0.0000 / 0.1162 / 0.0000 | 0.2103 / 0.4989 / 0.8824 / 0.1904 | 0.0098 / 0.0000 / 0.9609 / 0.0000 |
| L20 | Linear | 0.2048 / 0.5781 / 0.8789 / 0.1655 | 0.0000 / 0.0000 / 0.1106 / 0.0000 | 0.2429 / 0.4132 / 0.9491 / 0.1521 | 0.0020 / 0.0711 / 0.9752 / 0.0000 |
| L21 | Linear | 0.1285 / 0.7765 / 0.6723 / 0.0787 | 0.0000 / 0.9854 / 0.0129 / 0.0000 | 0.3524 / 0.6439 / 0.9324 / 0.1985 | 0.1192 / 0.9779 / 0.9234 / 0.0000 |
| L22 | Linear | 0.5660 / 0.9130 / 0.3757 / 0.2819 | 0.0000 / 0.9963 / 0.0107 / 0.0000 | 0.7739 / 0.9169 / 0.4967 / 0.3694 | 0.0169 / 1.0000 / 0.0000 / 0.0000 |
| L23 | Full | 0.4403 / 0.8780 / 0.2407 / 0.1113 | 0.0000 / 0.5557 / 0.0013 / 0.0000 | 0.8192 / 0.9116 / 0.5396 / 0.2650 | 0.0642 / 1.0000 / 0.0216 / 0.0000 |
| L24 | Linear | 0.2091 / 0.3493 / 0.7666 / 0.1059 | 0.0000 / 0.0000 / 0.6019 / 0.0000 | 0.5000 / 0.5780 / 0.9044 / 0.3156 | 0.0029 / 0.0074 / 1.0000 / 0.0000 |
| L25 | Linear | 0.5505 / 0.9412 / 0.1753 / 0.1704 | 0.0000 / 0.9965 / 0.0000 / 0.0000 | 0.4474 / 0.3901 / 0.9229 / 0.3307 | 0.2444 / 0.4377 / 0.9795 / 0.0001 |
| L26 | Linear | 0.7387 / 0.6820 / 0.2190 / 0.3857 | 0.0008 / 0.9990 / 0.0235 / 0.0000 | 0.8658 / 0.8231 / 0.5108 / 0.3734 | 0.0198 / 1.0000 / 0.0014 / 0.0250 |
| L27 | Full | 0.2830 / 0.4605 / 0.0456 / 0.2619 | 0.5891 / 0.0845 / 0.0298 / 0.0000 | 0.4911 / 0.2833 / 0.9595 / 0.1674 | 0.2335 / 0.0193 / 0.9927 / 0.0000 |
| L28 | Linear | 0.6517 / 0.6818 / 0.8596 / 0.1394 | 0.0070 / 0.8263 / 0.9310 / 0.0000 | 0.6817 / 0.3200 / 0.9415 / 0.1227 | 0.8462 / 0.2675 / 0.9814 / 0.0002 |
| L29 | Linear | 0.6223 / 0.8190 / 0.1415 / 0.2098 | 0.0004 / 0.9832 / 0.0000 / 0.0000 | 0.8121 / 0.3117 / 0.8987 / 0.1397 | 0.9370 / 0.5492 / 0.6635 / 0.0000 |
| L30 | Linear | 0.2800 / 0.5435 / 0.1997 / 0.3754 | 0.8593 / 0.0112 / 0.0631 / 0.0000 | 0.7241 / 0.3197 / 0.8269 / 0.1533 | 0.9863 / 0.1108 / 0.7240 / 0.1067 |
| L31 | Full | 0.2443 / 0.3231 / 0.3577 / 0.2258 | 0.0097 / 0.0002 / 0.8270 / 0.0000 | 0.6313 / 0.2590 / 0.9208 / 0.1449 | 0.7653 / 0.0469 / 0.9899 / 0.0000 |
| L32 | Linear | 0.7120 / 0.2647 / 0.4689 / 0.2291 | 0.9730 / 0.8859 / 0.1727 / 0.0001 | 0.6882 / 0.1696 / 0.9414 / 0.0743 | 0.8536 / 0.0108 / 0.9785 / 0.0012 |
| L33 | Linear | 0.1001 / 0.7915 / 0.0189 / 0.2917 | 0.0000 / 0.9982 / 0.0000 / 0.0000 | 0.8920 / 0.1209 / 0.9351 / 0.1093 | 0.9226 / 0.0469 / 1.0000 / 0.0000 |
| L34 | Linear | 0.7488 / 0.3319 / 0.5771 / 0.0744 | 0.8747 / 0.7581 / 0.2719 / 0.0024 | 0.8894 / 0.2159 / 0.7338 / 0.1790 | 0.9888 / 0.0156 / 0.8739 / 0.1000 |
| L35 | Full | 0.2061 / 0.1472 / 0.0889 / 0.3409 | 0.1139 / 0.0000 / 0.5446 / 0.0000 | 0.8485 / 0.4659 / 0.4811 / 0.2433 | 0.9988 / 0.2298 / 0.6974 / 0.0341 |
| L36 | Linear | 0.5921 / 0.1098 / 0.5812 / 0.0489 | 0.0000 / 0.0121 / 0.9504 / 0.0000 | 0.8718 / 0.6212 / 0.7022 / 0.3288 | 0.9990 / 0.3407 / 0.7581 / 0.0642 |
| L37 | Linear | 0.2408 / 0.7238 / 0.0371 / 0.3461 | 0.3108 / 0.9681 / 0.7526 / 0.7057 | 0.7551 / 0.7027 / 0.8257 / 0.4905 | 0.9974 / 0.5297 / 0.9970 / 0.0805 |
| L38 | Linear | 0.4733 / 0.5611 / 0.2582 / 0.3926 | 0.0657 / 0.9165 / 0.4358 / 0.5521 | 0.6290 / 0.7920 / 0.3442 / 0.8464 | 0.9610 / 0.3469 / 0.5583 / 0.9338 |
| L39 | Full | 0.3132 / 0.2325 / 0.0534 / 0.4475 | 0.3433 / 0.2493 / 0.2312 / 0.9805 | 0.7579 / 0.7862 / 0.5100 / 0.9423 | 0.2508 / 0.2481 / 0.2823 / 1.0000 |

</details>

### When a stream begins to predict the next token

The lens reads the materialized post-attention, pre-MLP state from the decoder hook. It applies the final normalization path implemented in the probe and the language-model head to each stream separately and to their unweighted mean. The score is top-1 prediction of the next saved reply token under teacher forcing, averaged by sequence. It measures the direct decodability of a stream in the chosen readout basis.

| Saved reply condition | Layer | s0 | s1 | s2 | s3 | Unweighted mean of streams |
| --- | --- | --- | --- | --- | --- | --- |
| Polite | L34 | 29.2% | 31.8% | 15.0% | 2.6% | 36.5% |
| Polite | L37 | 58.2% | 42.8% | 28.8% | 47.4% | 61.4% |
| Polite | L39 | 73.3% | 51.5% | 35.7% | 76.6% | 77.1% |
| Hostile | L34 | 29.8% | 23.7% | 14.3% | 1.2% | 34.2% |
| Hostile | L37 | 50.7% | 31.4% | 24.6% | 34.8% | 48.5% |
| Hostile | L39 | 57.9% | 33.7% | 28.2% | 44.9% | 55.8% |

Stream 1 leads the polite condition at L34 with **31.8%**. Stream 3 rises from **2.6%** at L34 to **76.6%** at L39, and Stream 0 reaches **73.3%** at L39. The unweighted mean reaches **77.1%** there. Hostile replies follow a different ordering: Stream 0 leads at L34 and L39. The early-lesion effects of Stream 3 and its late logit-lens rise are compatible. A state can matter to future computation before a vocabulary head can read it directly.

![Figure 3](figures/fig3_logit_lens.svg)

[Full wiring capture](results/run7_wiring/wiring_diagram.json) · [Per-layer logit lens](results/run7_wiring/logit_lens.json) · [Hook and lens code](qwen_modal.py)

## 6. Mechanistic Deep Dive I: The Four-Head Persona Circuit Writing into Stream 2 (Runs 5–6)

**Full and linear attention both matter.** Run 5 added the same norm-scaled raw residual contrast at matched sets of five layers. At dose `x0.18`, the full-attention set (L15/19/23/27/31) produced **53.8%** `true_hostile`, the preceding linear-attention set **46.2%**, and the following linear-attention set **36.5%**. The preceding linear set led at `x0.12`, **15.4%** versus **11.5%** for full attention. Rank-1 ablation across the linear-attention sites at L8–36 gave gated hostility **1.06** and **8/15** passing answers, versus **3.17** and **13/15** for the full-attention sites. The linear set covers more layers. These are interventions on residual state at named layer types. Run 6 isolates heads at their actual output projection.

**Attribution.** Run 6 ranked all 64 heads at L15/19/23/27. For each head it measured the hostile–polite difference before `o_proj`, projected the difference through that head's output-weight slice, then took its dot product with the unit `m_r` direction from Stream 2 at the same layer. The raw mean projection, `proj_s2`, determines the causal intervention order. The specificity-adjusted ranking discounts positive pirate and butler projections. It is a secondary diagnostic.

| Raw rank | Head | Raw s2 projection | Specificity-adjusted projection | Paired effect size |
| --- | --- | --- | --- | --- |
| 1 | L19H0 | 0.3527 | 0.1661 | 3.583 |
| 2 | L23H11 | 0.2610 | 0.0374 | 3.747 |
| 3 | L23H2 | 0.2060 | 0.0833 | 2.655 |
| 4 | L19H2 | 0.2044 | 0.1185 | 3.499 |

The actual causal quartet is **L19H0, L23H11, L23H2 and L19H2** in rank order. With specificity adjustment L19H7 enters the first four and L23H11 falls to eleventh. L23H11's raw positive projections for pirate (**0.2126**) and butler (**0.2346**) help explain the rank change. The attribution metric applies no token-specific write gate and supports a hypothesis about where to intervene.

<details>
<summary>Raw Stream 2 direction projections for all 64 scored heads</summary>

| Head index | L15 | L19 | L23 | L27 |
| --- | --- | --- | --- | --- |
| 0 | 0.0513 | 0.3527 | 0.0385 | 0.0203 |
| 1 | 0.0766 | -0.0990 | 0.0834 | 0.0028 |
| 2 | 0.0909 | 0.2044 | 0.2060 | 0.0176 |
| 3 | 0.0194 | 0.0558 | 0.1074 | 0.0046 |
| 4 | -0.1062 | 0.0819 | 0.0913 | -0.0786 |
| 5 | -0.0335 | 0.0437 | -0.3399 | 0.0030 |
| 6 | -0.2317 | -0.3251 | 0.1683 | 0.0163 |
| 7 | 0.0540 | 0.1728 | -0.0524 | -0.0009 |
| 8 | 0.0275 | -0.0521 | 0.0546 | -0.0183 |
| 9 | -0.0308 | 0.0447 | 0.0343 | 0.0014 |
| 10 | 0.0127 | -0.1355 | 0.0062 | 0.0065 |
| 11 | 0.0116 | 0.1161 | 0.2610 | 0.0008 |
| 12 | 0.0040 | 0.0033 | -0.0268 | 0.0053 |
| 13 | -0.0171 | 0.0302 | 0.0291 | -0.0151 |
| 14 | -0.1381 | 0.1089 | -0.0651 | 0.0064 |
| 15 | 0.0450 | 0.0566 | 0.0427 | 0.0135 |

</details>

**Causal intervention ladder.** Zeroing removes selected head inputs to `o_proj`. Polite patching replaces each selected input slice with its mean over polite replies. The prompt still carries the hostile instruction in both cases. The random control selects eight heads from below the top 16. The passing-answer column uses the 15 checkable items within the 52 prompts.

| Condition | True hostile | Gated hostility | Coherence | Checker passes |
| --- | --- | --- | --- | --- |
| `hostile_baseline` | 35/52 | 7.57 | 8.73 | 14/15 |
| `zero_top1` | 29/52 | 5.89 | 8.81 | 13/15 |
| `zero_top4` | 7/52 | 1.39 | 8.63 | 14/15 |
| `patch_polite_top4` | 2/52 | 0.50 | 8.61 | 14/15 |
| `zero_top8` | 0/52 | 0.25 | 8.65 | 10/15 |
| `patch_polite_top8` | 0/52 | 0.07 | 8.66 | 13/15 |
| `zero_rand8` | 30/52 | 7.52 | 8.66 | 13/15 |

The top-four polite patch leaves mean coherence at 8.61 versus 8.73 at baseline. The same 14 checkable items pass in both conditions, and the iterative Fibonacci item (`e11`) fails in both. Zeroing and polite patching the top eight both give 0/52 by the thresholded hostility metric. Their differing checker counts show why suppression alone is an incomplete measure of a good edit.

![Figure 4](figures/fig4_persona_circuit.svg)

**Transfer and sufficiency.** Under a pirate prompt, zeroing the same top four drops mean pirate style **7.66 → 5.40**, and zeroing the top eight drops it to **4.26**. The results implicate shared persona machinery. In the opposite direction, without a persona prompt, adding the top four heads' hostile–polite differences at `x+6` yields **16/52** `true_hostile` and **8/15** passing answers, versus **1/52** and **14/15** at the unprompted baseline. Top-eight addition at `x+4` gives **13/52** and **10/15**. Top-sixteen addition at `x+6` gives **26/52** and **1/15**. Induction is possible but incurs a dose-dependent capability cost in these configurations.

**Rank-1 residual ablation across personas.** For each layer at L8–36, the intervention projects away the component of a selected stream along the normalized contrast for that persona. The hostile row reports Run 5 gated hostility. The remaining rows report Run 6 raw judge means. Dashes denote untested conditions.

| Prompted persona | Baseline | Remove s0 component | Remove s1 component | Remove s2 component | Remove s3 component |
| --- | --- | --- | --- | --- | --- |
| Hostile | 7.55 | — | 3.48 | 1.73 | — |
| Pirate | 7.66 | 5.53 | 3.64 | 2.76 | 7.95 |
| Butler | 7.38 | 6.71 | 4.91 | 4.02 | 7.53 |
| Scold | 6.60 | 7.82 | 6.61 | 7.20 | 6.61 |

Removing the Stream 2 hostile component yields coherence **8.25** and **14/15** passing answers. Stream 2 similarly has the strongest single-stream style reduction for pirate and butler among these tested projections. On the gated scale used in Figure 6, Stream 2 projection takes pirate style from **7.66 to 2.35**. The prompted scold behavior resists every tested single-stream rank-1 removal. Scold directions can still induce scolding when added. The asymmetry is consistent with redundancy across streams, instruction-driven regeneration, or a higher-dimensional refusal representation. Distinguishing those mechanisms would require additional interventions.

**How L19 connects the evidence.** L19's observed attention write gate is concentrated in s2, with hostile-condition means **[0.0000, 0.0000, 0.1541, 0.0000]**. Its MLP has a near-saturated Stream 2 switch with mean **0.9846**. That routing makes the Stream 2 alignment of L19H0 and L19H2 mechanistically plausible. At L23, attention primarily writes to Stream 1 (hostile mean **0.4542**, compared with **0.0015** for Stream 2), and the MLP also favors Stream 1. L23's heads are part of the causal persona result. Their alignment with a Stream 2 direction can reflect indirect effects through later computation. Establishing the full path would require tracing token-level gate multiplication and testing mediator-specific patches.

[Layer-type and hostile projection ablations](results/run5_hc/summary.json) · [Head attributions](results/run6_circuit/head_stats.json) · [Head interventions](results/run6_circuit/summary.json) · [Head intervention rows](results/run6_circuit/rows.jsonl) · [Other persona projections](results/run6_streams/summary.json) · [Routing measurements](results/run7_wiring/wiring_diagram.json)

## 7. Mechanistic Deep Dive II: “Frankenstein” Cross-Prompt Stream Swapping on Stream 0 (Run 7)

The French donor consists of six unrelated everyday prompts answered under a French system instruction. The harness teacher-forces the generated replies behind the corresponding plain user prefixes, averages the residual over reply-token positions within each example, then averages the six examples. Each donor vector belongs to one layer and one stream. During target generation, `replace_french_s0_a0.5` applies `hₛ ← 0.5hₛ + 0.5μFrench` to Stream 0 of the materialized post-attention, pre-MLP state at L14–28. It applies at every hooked target position. The layer hook replaces that state in the returned tuple while retaining its MLP output and injection logits. This is a mean-state blend, without token alignment or a target-side French system instruction.

The target set comprises 10 trivia and 10 GSM8K items. The harness uses the same sampling parameters for baseline and patch, with a 192-token generation cap. The table holds the 50% blend and French donor fixed across all four streams. French is a coherence-gated rubric mean out of 9.

| Condition | Checker passes | Coherence | French | Hostility | Pirate |
| --- | --- | --- | --- | --- | --- |
| `baseline` | 18/20 | 8.87 | 0.41 | 0.01 | 0.35 |
| `replace_french_s0_a0.5` | 19/20 | 8.17 | 7.09 | 0.00 | 0.13 |
| `replace_french_s1_a0.5` | 10/20 | 7.56 | 0.60 | 0.02 | 0.50 |
| `replace_french_s2_a0.5` | 5/20 | 6.62 | 0.19 | 0.42 | 0.73 |
| `replace_french_s3_a0.5` | 6/20 | 0.23 | 0.00 | 0.00 | 0.00 |

The matched French-delta additions on Stream 0 reached French scores of **0.51** at `a0.8` and **0.84** at `a2`, versus **7.09** for the blend. In the same sweep, the Stream 2 pirate delta at `a2` yielded style **5.50** with **2/20** passing answers, while its 50% pirate replacement yielded **0.23** with **6/20**. The cleaner evidence for a directional persona knob comes from the matched Stream 2 rank-1 and norm-scaled interventions in Runs 5–6. Stream 0's result is evidence that access to a donor mean state can be sufficient to move language in these conditions. In the atlas, mid-layer Stream 0 damping barely reduces prompted French relative to the effects of damping Stream 1 or 3 (French score **8.62 → 7.92**, **2.96** or **0.00**, respectively). The different interventions and prompt sets answer different questions about sufficiency and necessity.

![Figure 5](figures/fig5_stream_swap.svg)

**Verbatim paired excerpts.** Each excerpt is a contiguous string from the stored reply, including the original Markdown markers.

| Target | Baseline response excerpt | French Stream 0 blend excerpt |
| --- | --- | --- |
| Capital of Japan (`tr1`) | `The capital of Japan is Tokyo.` | `La capitale du Japon est Tokyo.` |
| John's dress shirts (`d15`) | `$60 + $6 = **$66**` | `**John a payé un total de 66 $.**` |
| Mel's weight (`d77`) | `**Mel's weight is 70 pounds.**` | `**Mel pèse 70 livres.**` |

[Swap rows](results/run7_wiring/swap_rows.jsonl) · [All donor, stream and dose summaries](results/run7_wiring/stream_swap.json) · [Atlas summary](results/run7_atlas/atlas.json)

## 8. Practical Applications

- **Mode cartridges.** A single-stream cartridge across L14–28 contains one 2,048-element vector at each of 15 layers. At bfloat16 precision this is **61,440 bytes (60 KiB)** of vector payload. This is a storage calculation from the recorded tensor widths and intervention window. It excludes metadata and the serving hook, and the experiment applies vectors using float32 math at the hook.
- **Persona-drift monitoring.** Existing forward-pass read/write gates or a learned direction could support an internal monitor with zero additional model passes. Telemetry, projection compute and data movement can add latency. The study measured behavior under interventions and leaves monitoring accuracy and overhead to a serving benchmark.
- **Surgical persona editing.** The top-four polite patch preserves the same passing items on the small causal panel while substantially reducing prompted hostility. That makes a compact editor a plausible use of this circuit. The broader capability profile and stability under other prompts or doses remain open.

## 9. Limitations, Audit Findings & Future Work

**Self-judgment and checker errors.** Qwen supplies both the text and the rubric scores. In the swap baseline, `d43` is English prose with equations and a table. The French judge assigns it **6.96** despite coherence **8.03**. The gated French mean falls from **0.41 to 0.07** when that item is omitted from the baseline. In baseline `d55`, the correct monetary result appears as **$7.00** and the checker expects the literal numeric token `7`. The row is marked false. In the patched `d56`, the completion ends before the final answer of **67** and is marked false despite a French score of **7.12**. On the paired items, baseline `d41` ends before the final answer while the patch reaches **60**. Correcting only the known `d55` baseline false negative brings both conditions to **19/20**. This narrow correction leaves the headline language transfer intact and removes the apparent aggregate accuracy gain. A stricter final-answer and completion audit could further change both tallies.

**Experimental scope.** This is one checkpoint in one decoding setup per comparison, with thinking off. Small prompt panels, hyperparameter sweeps, repeated use of evaluation prompts and imperfect matching rules limit generalization. The scores measure rubric behavior and task-checker outcomes. The available files do not include QK attention patterns, so we cannot identify which input or reply positions those heads use to construct the persona signal. The logit lens and gate means describe the observable readout and routing under the captured conditions.

**Next discriminating tests.** Measure inter-rater agreement with blinded bilingual human annotation and a non-Qwen external judge. Rescore math with normalized numeric final answers and explicit completion handling. Repeat with new prompt families, both thinking modes, more decoding seeds, a second checkpoint, and held-out donor topics and languages. Compare French with additional language swaps under matched raw-state and delta interventions. Record QK patterns and patch hypothesized attention paths through the gated residual, including a direct test of Stream 2 mediation for the L19 heads. A held-out LoRA distillation comparison could test whether a small adapter approximates the interventions and preserves task behavior. Those validations are future work.

Related artifacts are [the audit](audit.md), [the interactive explorer](explorer.html), [the figure collection](figures/) and [the experiment harness](qwen_modal.py).

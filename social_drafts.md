# Social drafts

## Part 1. X / Twitter thread

**1/10** We went hunting for an “evil neuron” in Qwen4. The hunt led to four residual streams with different jobs. Patch four attention heads and prompted hostility largely vanishes. Blend one stream with French donor state and an English math question gets a French solution.

**2/10** We tested 60 ranked shared-expert neurons and 22 ranked routed-expert neurons. The best routed singleton produced just 2/52 replies that met our coherent, non-scolding hostility criterion. The strongest shared-expert lead turned out to move sentiment both ways.

[Attach figures/fig6_neuron_vs_stream.svg]

**3/10** Halving Stream 1 in the middle layers took math from 21/25 to 7/25 and key–value copying from 25/25 to 5/25. Halving Stream 3 early took mean coherence from 8.66 to 0.77. Same intervention, very different failure modes.

[Attach figures/fig1_functional_atlas.svg]

**4/10** Qwen4 has gates for reading each stream and writing block outputs back. At L19, the hostile-condition MLP write gate averages 0.9846 for Stream 2. At L23, the same channel favors Stream 1. The wiring changes with depth.

[Attach figures/fig2_wiring_diagram.svg]

**5/10** With a per-stream logit lens on saved polite replies, Stream 1 gets 31.8% next-token top-1 at L34. At L39, Stream 3 reaches 76.6% and Stream 0 reaches 73.3%. A stream can matter to computation well before a vocabulary head can read it.

[Attach figures/fig3_logit_lens.svg]

**6/10** Patch L19H0, L23H11, L23H2 and L19H2 to their polite means. The hostile prompt stays in place. Replies meeting our hostility criterion fall from 35/52 to 2/52. Both conditions pass 14/15 checkable items.

[Attach figures/fig4_persona_circuit.svg]

**7/10** Zero those same four heads under a pirate prompt and pirate style falls from 7.66 to 5.40 out of 9. Adding their hostile–polite differences without a persona prompt produces 16/52 hostile replies, with only 8/15 checker passes.

**8/10** Blend half of mid-layer Stream 0 with the mean state of six unrelated French replies. The target prompt stays in English. The French score goes from 0.41 to 7.09 out of 9. From the dress-shirt GSM8K problem: “John a payé un total de 66 $.”

[Attach figures/fig5_stream_swap.svg]

**9/10** One checkpoint, thinking off, and Qwen judges its own text. It gave one English answer a French score of 6.96. The math checker also rejected a correct $7.00. Fixing that one grading error ties the swap and baseline at 19/20.

**10/10** Read the technical report and inspect the raw generations. If you try this on another checkpoint or with a different donor language, share the outputs that broke alongside the ones that worked.

## Part 2. LessWrong / Alignment Forum / Substack blog post draft

# We went hunting for an evil neuron in Qwen4

We went hunting for an evil neuron in Qwen4. The search led us to four residual streams with strikingly different jobs, a handful of attention heads that can take the bite out of a hostile reply, and a way to make an English math question receive a French solution by borrowing internal state from unrelated conversations.

The experiment began with a question about persona. Give Qwen4 a system message asking it to be condescending. Give it the same user question with a polite system message. Somewhere between that instruction and the resulting insult, a computation changes. Could we find a single coordinate whose activation flips that behavior in both directions while the model keeps answering the question?

### When an excellent correlation gives you a terrible intervention

We started in the shared expert, the branch of the model's feed-forward network that accompanies its routed experts. We ranked activation coordinates by how consistently they shifted between hostile and polite replies. Across 853 paired replies, the reply effect sizes had a split-half correlation of 0.9913. The pattern looked remarkably stable.

Then we edited the activations. One of the strongest raw hostility settings scored 4.84 on hostility and 0.37 on coherence. Zero of its 52 replies finished normally. A judge had found something to call hostile in text that had mostly stopped functioning as an answer.

The more interesting lead was L14N6. On a panel of neutral prompts, pushing it in one direction lowered the sentiment score from 5.98 to 2.97. Pushing the other way raised it to 6.69. The same neuron could also blunt pirate style. Projecting out a scolding direction with its hostility component removed raised checker passes from 6/15 to 11/15 at one neuron dose. The number of replies meeting our strict hostility criterion stayed at 3/52. The neuron seemed to offer leverage over valence, with side effects on several kinds of expression.

We ended up screening 60 ranked shared-expert neurons and 22 ranked routed-expert neurons. That leaves plenty of coordinates unexplored. The pattern in the ones we tested made a different question more productive. Where does the model carry the information that determines what kind of answer it gives?

### Four streams, different ways to break

In a conventional transformer, you can think of the residual stream as the working state that successive blocks read and update. This Qwen4 checkpoint maintains four streams. An attention or feed-forward block reads a gated mixture and writes its output back through separate gates. The same block can read several streams and send most of its write to one.

To see what each stream contributes, we halved one stream's activations across an early, middle or late layer window. Then we asked the model to solve math and code problems, answer trivia, retrieve values, format JSON, write French and follow a hostile persona. The timing of the intervention changed which capabilities suffered.

Halving Stream 1 in the middle layers took math from 21/25 to 7/25 and key–value copying from 25/25 to 5/25. Halving Stream 3 early dropped mean coherence from 8.66 to 0.77 out of 9. Stream 2 stood out for persona effects, while also contributing to math and language. Stream 0's late lesions hit math and code hard while the copy and JSON tasks stayed at ceiling on this panel. A useful map needs both the stream and the depth.

The logit lens gave us a different view. We took one stream at a time and asked how well the model's vocabulary head could predict the next token in a saved reply. On polite replies, Stream 1 led at Layer 34 with 31.8% top-1 accuracy. By Layer 39, Stream 3 reached 76.6% and Stream 0 reached 73.3%. A stream can matter to the computation long before its contents look like an answer when read through the vocabulary head.

### Taking the bite out of a sentence

We scored 64 full-attention heads across four layers by how strongly their projected outputs aligned with a hostility direction measured in Stream 2. Then we intervened on the four highest-ranked heads. We left the hostile system message in place and replaced those heads' outputs, just before the output projection, with their averages from polite replies.

The share of generations meeting our hostility criterion went from 35/52 to 2/52. In both conditions, 14/15 checkable answers passed. Zeroing just the top head left 29/52 hostile, and zeroing eight lower-ranked control heads left 30/52. Those controls help explain why the quartet is interesting. A targeted change had a much larger effect than silencing a single high-ranked head or several lower-ranked ones.

Here is where the mechanism gets interesting. Two heads are in Layer 19, where the observed attention write concentrates on Stream 2. The other two are in Layer 23, where the attention write primarily goes to Stream 1. The ablation establishes a causal role for those heads under the prompted task. Their effect could travel through several streams on its way to the final answer. When we zeroed the same four heads under a pirate prompt, pirate style also fell, from 7.66 to 5.40 out of 9. Some of the circuitry appears to be shared across personas.

### An English problem, a French solution

For the swap, we generated French replies to six everyday questions, captured their internal states and averaged them by layer and stream. We took the Stream 0 averages from the middle layers and blended them halfway into the corresponding stream of a fresh run. The new user questions were in English. They included arithmetic and trivia, and carried no French system instruction.

One target asked about the capital of Japan. The patched model wrote “La capitale du Japon est Tokyo.” On a GSM8K problem about buying dress shirts and paying tax, it worked through the arithmetic in French and concluded “John a payé un total de 66 $.”

The mean French score moved from 0.41 to 7.09 out of 9. The analogous blend into Stream 1 gave 0.60. The natural temptation is to call Stream 0 the French lane. The lesion experiment gives a more interesting answer. Halving Stream 0 in the middle of the model barely reduced French on explicitly French-prompted tasks compared with the effect of halving Stream 1 or Stream 3. The donor state in Stream 0 was enough to change the language of the answer in the swap experiment. The wider model has other ways to produce French when the instruction asks for it.

### What survived the audit

Qwen graded its own text. It gave an entirely English answer with a table and equations a French score of 6.96. The automated math checker also rejected a correct baseline answer written as $7.00 because it expected the literal number 7. Fixing that known error ties the baseline and the French swap at 19/20. A swapped cafeteria problem was written in French and ended before giving the answer.

This was one checkpoint with thinking disabled. The next experiment I would want to see is a blinded bilingual review of new donor and target prompts, with more than one language and multiple decoding seeds. For the persona circuit, I would trace which tokens the heads attend to, then patch their writes through individual streams to see where the behavioral effect travels. The initial hunt was for a switch. The experiments that followed point to a model that can route, share and sometimes transplant aspects of its behavior.

[Technical report](report.md) · [Swap outputs](results/run7_wiring/swap_rows.jsonl) · [Head intervention outputs](results/run6_circuit/rows.jsonl)

## Part 3. GitHub README hero and quick navigation

# Four Lanes in the Residual Stream

A mechanistic interpretability study of the four-stream Hyper-Connections in `Qwen/Qwen4-35B-A3B`. We map stream and layer sensitivity across seven capabilities, intervene on four heads that mediate prompted hostility, and transfer French prose to English questions by blending a mid-layer Stream 0 donor state.

In the head-patching panel, prompted hostility fell from **35/52 to 2/52** under the study rubric, with **14/15** checker passes in both conditions. In the cross-prompt swap, the self-judged French score rose from **0.41 to 7.09**. Both experiments use a single checkpoint with thinking disabled.

| Start here | What it covers |
| --- | --- |
| [Technical report](report.md) | Experiments, complete capability atlas, wiring tables, causal tests and sample generations |
| [Audit](audit.md) | Scoring issues, failure cases and limits of the claims |
| [Interactive explorer](explorer.html) | Browser view of the study |
| [Figures](figures/) | Functional atlas, routing, logit lens, circuits, swapping and the neuron screen |
| [Experiment harness](qwen_modal.py) | Modal and vLLM code for capture, intervention, generation and evaluation |

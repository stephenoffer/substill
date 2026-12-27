# Beyond synapse elimination: neurobiology mechanisms that might make an LLM smaller at equal quality

Third literature review for the brain-inspired experiments. Written December 2026.

It extends `topology/literature.md` and `topology/literature_structural.md` and does not repeat them. Those reviews already cover synapse elimination by relative activity, spine turnover, neurotrophins, complement and microglia, CD47 and SIRPα, homeostatic and synaptic scaling, developmental pruning schedules, silent synapses, the sleep downscaling hypothesis and a wake/sleep prune schedule (`literature_structural.md` §1.8 and Algorithm 2), tag-and-capture as a two-key pruning rule (Algorithm 4), wiring-cost penalties (BIMT, seRNN), and the ML methods built on them (RigL, SET, GMP, AC/DC, DSnoT, SparseGPT, Wanda, OWL, SquareHead, MaskLLM, OATS). Where this file depends on them it points to the section.

**How to read the citations.** Every reference has a URL that I opened or that came back in a search result. "Full text read" means I extracted the paper's text and took the numbers from it. Otherwise the numbers come from an abstract or a search summary, and the entry says so where it matters. *(unverified)* marks a claim I could not check against a primary source.

**The baseline (G70).** The best recipe so far is `gradual` in `topology/grow.py`: substill's per-row OBS prune and refit to a starting sparsity, then, during the first part of 3,000 distillation steps (batch 4 × 1,024 tokens, forward KL, about 12M tokens), each row loses its least active connections on a cubic schedule until 70% of decoder linear weights are zero, then the mask is fixed. At 70% it kept 65.4% of benchmark quality on Qwen2.5-0.5B (WikiText-2 perplexity 26.6) against 59.1% (29.1) for one-shot pruning then distillation, and 57.4% (25.3) against 56.2% (26.4) on Llama-3.2-1B (`topology/README.md`). Noise is about 0.7 points run to run plus about 1.5 points from the benchmarks.

**What "smaller" means here.** The experiments so far count non-zero weights. Several mechanisms below shrink the bits per weight, or replace weights with something cheaper, rather than reduce the count, so I report both. An unstructured mask is not free: stored as a bitmap it costs 1 bit per original weight, and entropy-coded it costs H(d) bits at density d (0.88 bits at 30% density). G70 in bf16 therefore costs about 0.3 × 16 + 0.9 ≈ 5.7 bits per original weight, 2.8 times smaller than the dense bf16 model rather than 3.3 times. (This arithmetic is mine.)

---

## Summary

- **The brain's clearest lesson about size is how few bits a synapse holds, not how few synapses it keeps.** Pairs of synapses between the same axon and dendrite come in about 24–26 distinguishable sizes, 4.1–4.7 bits each ([Bartol et al. 2015](#ref-bartol); [Samavat et al. 2024](#ref-samavat)). In ML the same holds: at a fixed number of total model bits, 4-bit weights give the best zero-shot accuracy ([Dettmers & Zettlemoyer 2023](#ref-dettmers)); quantization beats pruning at equal compression in most cases ([Kuzmin et al. 2023](#ref-kuzmin)); and pruning loses knowledge-intensive accuracy before quantization does ([Jaiswal et al. 2024](#ref-kick)). Quantizing G70's survivors to 4 bits would make it about 2.6 times smaller again. This is the experiment most likely to pass, and it needs almost no new code.
- **Predictive coding maps onto "low-rank prediction plus sparse residual".** One-shot, it beats pure pruning at 30–50% of parameters removed (Llama-3-8B at 50%: WikiText-2 perplexity 10.87 against 11.95 for SparseGPT, [Zhang & Papyan 2025](#ref-oats)), but results are reported only up to 50%, and at 70% the low-rank share appears to stop paying.
- **Activation sparsity is the brain's main energy saving and is large in LLMs** (fewer than 1% of cortical neurons substantially active at once, [Lennie 2003](#ref-lennie); 89% zero MLP activations in ReLU-converted LLaMA2-7B, [Song et al. 2025](#ref-prosparse)). But every LLM method I found skips weights per token rather than removing them, and substill's own survey found unit deletion expensive. It is a speed tool, not a size tool, unless a measurement shows many units that almost never fire.
- **Dendrites make each neuron a small network** (one hidden layer for a pyramidal cell with AMPA synapses, a 7-layer temporal convolutional network once NMDA receptors are added, [Beniaguev et al. 2021](#ref-beniaguev), full text read). The ML counterpart, multiplicative units, already won: at equal parameters a gated (SwiGLU) MLP beats a ReLU MLP, 1.944 against 1.997 log-perplexity ([Shazeer 2020](#ref-shazeer), full text read), and every model we compress uses it. I found no evidence that "fewer, richer units" lets a trained LLM be made smaller.
- **Cortical reuse (one circuit template repeated) works in ML only when trained in.** Converting a pretrained LLM to shared layers costs a lot per parameter saved: DeltaLLM removes 12% of parameters at 90% of quality ([Mikaelyan et al. 2025](#ref-deltallm)), and a recursive Gemma 1B made from Gemma 2B scores 51.7 against 61.7 after 15B tokens of uptraining ([Bae et al. 2025](#ref-rrt), full text read in part). Substill's unstructured pruning keeps 96% at 33% removed.
- **Neuromodulation lets few modulators reconfigure one wiring diagram** ([Marder 2012](#ref-marder2012); [Stroud et al. 2018](#ref-stroud)). Its ML analogues ((IA)³, hypernetworks, LoRA) save parameters when one model must serve many contexts, not when one language model must be shrunk.
- **Consolidation and metaplasticity say which weights to protect while others change.** Applied to recovery, that is an EWC-style anchor on high-Fisher weights during distillation. I found no paper that tests it for pruned-LLM recovery; it is cheap.
- **Degeneracy explains our negative results.** Many different parameter sets give the same circuit output ([Prinz et al. 2004](#ref-prinz)); sensitivities are "sloppy" over six decades ([Gutenkunst et al. 2007](#ref-gutenkunst)). In LLMs, once surviving weights are refit, the gaps between pruning criteria shrink as models grow ([Wagner et al. 2025](#ref-freelunch)), which is what Phase 1 found.
- **Brains are not wiring-minimal, and structured sparsity costs quality.** Macaque cortical wiring could be 32% shorter and *C. elegans* wiring 48% shorter if components were rearranged; long-range links are kept because they shorten processing paths ([Kaiser & Hilgetag 2006](#ref-kaiser)). In LLMs, block and N:M sparsity lose to unstructured sparsity at equal non-zeros, so modular sparsity is for speed.
- **Replay suggests changing what the student is trained on.** Distilling on the teacher's own generations, or on the student's, has measured benefits for quantized and pruned LLMs ([Liu et al. 2023](#ref-llmqat); [Agarwal et al. 2024](#ref-gkd); [Thangarasa et al. 2024](#ref-selfdata)). It has not been tested against C4 distillation at our budget.
- **The genome compresses wiring into rules.** A small network that maps pairs of neuron labels to weights compresses small networks 100–1,000 times while keeping most of their accuracy ([Shuvaev et al. 2024](#ref-shuvaev), full text read). For LLMs the closest result, weights stored as pseudo-random-generator seeds, performs like ordinary 3–4-bit quantization ([Shafipour et al. 2025](#ref-seedlm)).

**Ranked experiments** (details at the end): (1) quantize the survivors, bits not synapses; (2) low-rank prediction plus sparse residual at equal parameters; (3) replay, distilling on teacher-generated and loss-prioritized text; (4) consolidated recovery with a Fisher anchor; (5) a measurement of whether activation sparsity frees any weights.

---

## 1. Quantal and stochastic synapses: few bits per synapse

**(a) Biology.**
- Bartol et al. reconstructed hippocampal neuropil by serial-section electron microscopy and compared pairs of spines that share both the axon and the dendrite. The pairs were nearly identical in size, which bounds the noise in setting a synapse's strength. From that, they estimated at least 26 distinguishable synaptic strengths, about 4.7 bits per synapse. They also concluded that reaching that precision requires averaging activity over minutes, because single transmissions are stochastic ([Bartol et al. 2015](#ref-bartol)).
- A reanalysis with Shannon information on CA1 spine head volumes found about 24 distinguishable categories, 4.1–4.59 bits per synapse ([Samavat et al. 2024](#ref-samavat)).
- Single CA3–CA1 synapses potentiate in all-or-none steps rather than gradually ([Petersen et al. 1998](#ref-petersen)), and a later study extended this to depression ([O'Connor et al. 2005](#ref-oconnor)). `literature.md` §1.1 covers the related binary-plus-analog size distribution (Dorkenwald et al. 2022).
- Transmission is unreliable by design. Release probability varies widely even among synapses on one dendritic branch (coefficient of variation about 0.61, [Branco et al. 2008](#ref-branco2008), from a search summary), and a Shannon analysis shows that random release failures can make dendritic computation more energy-efficient ([Levy & Baxter 2002](#ref-levybaxter)).
- The picture is a brain with about 10¹⁴ synapses, each holding a few bits and transmitting noisily.

**(b) Closest ML and measured results.**
- **Bits are the right unit.** In more than 35,000 experiments on models from 19M to 176B parameters, zero-shot accuracy at a fixed total number of model bits rises as precision falls from 16 to 4 bits and reverses at 3 bits, so 4-bit is optimal ([Dettmers & Zettlemoyer 2023](#ref-dettmers)).
- **Quantization usually beats pruning at equal size.** Comparing 50% sparsity with INT8, 75% with INT4 and so on, quantization won in most cases; pruning helped only at very high compression ([Kuzmin et al. 2023](#ref-kuzmin)).
- **Pruning loses knowledge first.** On a knowledge-intensive benchmark suite, pruning methods lost accuracy at 25–30% sparsity while perplexity barely moved; quantization kept more ([Jaiswal et al. 2024](#ref-kick)). This matches Phase 1, where perplexity gains did not carry to the benchmarks.
- **Knowledge per parameter.** In controlled experiments, language models store about 2 bits of knowledge per parameter; int8 does not change that, and int4 needs training techniques to keep it ([Allen-Zhu & Li 2025](#ref-allenzhu), from the abstract and the authors' slides).
- **Joint pruning and quantization.** SparseGPT reports 50% sparsity plus 4-bit weights on OPT-175B with negligible perplexity increase ([Frantar & Alistarh 2023](#ref-sparsegpt), abstract). The two are not orthogonal: the extra error of combining them is smaller if one prunes first and quantizes second, and even then can add up to 13% to perplexity ([Harma et al. 2025](#ref-harma)). A production 2:4 Llama-3.1-8B recovered 98.4% of the dense model's scores with distillation (`literature_structural.md` §3.5); its 4-bit chat fine-tune kept 99.4% on AlpacaEval ([Neural Magic model card](#ref-sparsellamaq)).
- **A codebook, like 26 sizes.** Sensitivity-weighted k-means levels at 3 bits took LLaMA-7B's C4 perplexity from 28.26 (uniform levels) to 7.75; keeping 0.45% of weights as sparse full-precision outliers took it to 7.58 ([Kim et al., SqueezeLLM](#ref-squeezellm)).
- **Stochastic synapses as training noise.** Quantizing a random subset of weights on each forward pass lets gradients flow through the rest; it compressed RoBERTa to 14 MB at 82.5% MNLI accuracy ([Fan et al. 2021](#ref-quantnoise)).

**(c) Experiment: quantize the survivors.** Use G70's recipe unchanged and add 4-bit fake quantization of the surviving weights for the last 40% of steps, after the mask is frozen (prune first, quantize second). Substill already has `QuantizedLinear` and `qad_finetune` in `substill/compression/quantization.py` (per-group min-max fake quantization with a straight-through estimator). Two details matter. Compute each group's range over the kept weights only, and re-apply the mask after quantizing, because an asymmetric zero point does not map 0 to exactly 0. Initialize the levels by OBS rounding with the same Hessian substill uses for pruning (GPTQ-style; not in substill yet) or by min-max. Run the arms below and plot quality against bits per original weight, counting mask, scales and zero points:

| Arm | Bits per original weight (group 128, fp16 scale and zero) |
|---|---:|
| Dense bf16 teacher | 16 |
| G70, bf16 (baseline) | ≈ 5.7 |
| Q4: dense, 4-bit, same distillation | ≈ 4.3 |
| G30 + Q4 | ≈ 0.7 × 4.25 + 0.88 ≈ 3.9 |
| Q3: dense, 3-bit | ≈ 3.3 |
| G50 + Q4 | ≈ 0.5 × 4.25 + 1.0 ≈ 3.1 |
| G70 + Q4 | ≈ 0.3 × 4.25 + 0.88 ≈ 2.2 |

**(d) Estimate.** That G70 + Q4 stays within 1.5 points of G70, and so is 2.6 times smaller at equal quality, I put at about 70%. 4-bit training on top of an already recovered model usually costs little, but small models are more sensitive to quantization than the 7–8B models in most papers. That some quantized arm dominates G70 on the quality–bits curve (for example Q4 at 4.3 bits with much higher quality than G70 at 5.7) I put at about 85%. Whether sparsity still adds anything once weights are 4-bit (G50 + Q4 against Q3 at about equal bits) is a coin flip: Kuzmin et al. say pruning only pays at extreme compression. Cost: fake quantization adds roughly 10–20% to step time; no change to the pruning code.

---

## 2. Predictive coding: transmit the prediction error

**(a) Biology.**
- Srinivasan, Laughlin and Dubs proposed that retinal centre-surround receptive fields subtract a linear prediction of each point's intensity, made from its neighbours in space or its own past in time, so that only the unpredicted part is sent and the dynamic range needed shrinks ([Srinivasan et al. 1982](#ref-srinivasan)).
- In Rao and Ballard's hierarchical model, feedback from higher areas carries predictions and feedforward neurons carry the residual errors. Trained on natural images, the error units reproduced end-stopping and other extra-classical receptive-field effects ([Rao & Ballard 1999](#ref-raoballard)).
- The economy is that a cheap prediction carries the predictable bulk, and only a sparse residual needs dedicated signalling.

**(b) Closest ML and measured results.**
- **Low-rank plus sparse is "cheap prediction plus sparse error".** OATS splits each weight matrix into a low-rank part and a sparse part, counting both against the budget, with 25–30% of the non-zeros in the low-rank term ([Zhang & Papyan 2025](#ref-oats), full text read in part). At 50% compression on Llama-3-8B, WikiText-2 perplexity was 10.87 against 11.95 for SparseGPT and 12.36 for Wanda, and the eight-task average 65.71 against 64.66. On Llama-3-70B, perplexity was 4.78 against 5.27. Results are reported only at 30–50%.
- HASSLE-free solves the same split with a layer-wise reconstruction objective ([Makni et al. 2025](#ref-hassle), full text read in part). At 50% on Llama-3-8B, 3:8 sparsity plus low rank gave 11.36 perplexity against 12.40 for SparseGPT at 4:8. At 70% unstructured plus low rank it gave 49.13 (OATS 81.77). For comparison only, substill's own one-shot 70% on Llama-3.1-8B gave 37.2 (`topology/README.md`, Phase 2b), a different model version and evaluation pipeline. Taken together, the low-rank share pays at moderate sparsity and probably stops paying near 70%.
- SLiM adds quantization and a one-shot low-rank adapter, and reports up to 5.4–5.7 points of accuracy over SparseGPT plus OPTQ for 2:4 sparsity with 4-bit weights on LLaMA-2-7B ([SLiM](#ref-slim), version-dependent numbers).
- Substill's OBS refit is already a prediction step inside a row: a removed input's contribution is predicted from the kept inputs that correlate with it.

**(c) Experiment: predict, then prune the residual.** For each decoder linear layer, write `W ≈ UVᵀ + S`. Fit `UVᵀ` activation-aware, as the rank-r truncation of `(W − S)A^{1/2}` mapped back by `A^{-1/2}`, with `A = E[xxᵀ]` from substill's calibration. Fit `S` by substill's per-row OBS prune and refit of `W − UVᵀ`. Alternate a few times. Give the low-rank term κ = 10%, 20% or 30% of the layer's kept budget, so that `r(d_in + d_out) + nnz(S)` equals G70's non-zeros (on Llama-3.2-1B's MLP at 70% and κ = 20%, r ≈ 98). Then run G70's gradual schedule on `S`'s mask with `U` and `V` trained densely. Run at 50% and 70%. Keep it in its own folder (`experiments/predictive/`).

**(d) Estimate.** At 50%, about 40% that it beats gradual pruning by more than the noise after distillation; at 70%, about 25%, because the published one-shot gains shrink with sparsity and distillation tends to erase one-shot advantages (`literature_structural.md` §3.5). Cost: an SVD per layer per alternation (seconds to minutes at 1B) and a small dense matmul per layer at inference.

---

## 3. Sparse coding, lateral inhibition and energy budgets

**(a) Biology.**
- A learning rule that seeks a sparse linear code for natural images produces localized, oriented, bandpass receptive fields like those of V1 simple cells ([Olshausen & Field 1996](#ref-olshausen)).
- Energy sets the sparsity. Signalling cost rises steeply with firing rate ([Attwell & Laughlin 2001](#ref-attwell)); in a later summary of that model, about half the signalling energy goes to postsynaptic glutamate receptors and 21% to action potentials *(from a citing paper)*. From the cost of a spike and the cortex's energy supply, Lennie estimated that possibly fewer than 1% of cortical neurons can be substantially active at once ([Lennie 2003](#ref-lennie)).
- Lateral inhibition implements this as divisive normalization, a canonical computation found from invertebrate olfaction to mammalian cortex ([Carandini & Heeger 2012](#ref-carandini)).
- The brain keeps many neurons and uses few at a time. Its sparsity is in activity, which saves energy, not in the number of neurons stored.

**(b) Closest ML and measured results.**
- **Activation sparsity emerges in trained transformers.** In T5-Base, 2.7% of MLP activations are non-zero on average across layers (1.1% to 12.0% by layer), and 6.3% in ViT-B/16; density starts near 50% at initialization, and the sparsity seems to come from optimization rather than the data ([Li et al. 2023](#ref-lazy)).
- **ReLUfication.** OPT models exceed 90% activation sparsity in every layer; Llama and Falcon fine-tuned to ReLU quickly regain their quality, and inference FLOPs fall up to threefold ([Mirzadeh et al. 2024](#ref-relu)). ProSparse adds a progressive sparsity penalty and a shifted threshold: 89.3% sparsity on LLaMA2-7B and 88.8% on LLaMA2-13B at performance comparable to the originals, and up to 4.52 times faster inference with PowerInfer ([Song et al. 2025](#ref-prosparse)).
- **Training-free thresholds.** CATS zeroes small gated-MLP activations: 50% sparsity on Mistral-7B and Llama2-7B/13B with about 1.5% average degradation and about 15% lower token latency ([Lee et al. 2024](#ref-cats)). TEAL thresholds hidden states throughout the model: 40–50% model-wide sparsity with minimal loss on 7B–70B models, 1.53 and 1.8 times faster decoding, and compatible with weight quantization ([Liu et al. 2025](#ref-teal)).
- **Contextual sparsity.** On OPT-175B, up to 80% of attention heads and 95% of MLP neurons can be skipped per input; Deja Vu predicts which, for over 2 times the speed of FasterTransformer ([Liu et al. 2023](#ref-dejavu)). MoEfication splits a dense FFN into experts and uses 10–30% of FFN parameters per input at over 95% of performance on T5 and BERT ([Zhang et al. 2022](#ref-moefication)). Top-K activation sparsity trained with a straight-through estimator matches the dense model at about 40% sparsity with the same size and tokens ([Wang et al. 2024](#ref-qsparse), abstract).
- **k-WTA with sparse weights.** Numenta's networks combine sparse weights and k-winners-take-all activations for robustness ([Ahmad & Scheinkman 2019](#ref-ahmad)); packing several sparse weight matrices into one dense block gave up to 100 times inference throughput on FPGAs without loss against unstructured sparsity ([Hunter et al. 2022](#ref-hunter)).
- **Pruning that anticipates activation sparsity.** DuoGPT extends the OBC framework so that the weight update during pruning compensates for the error of sparse activations, and reports up to 9.17% higher accuracy than structured pruning at the same 1.39 times speedup on LLaMA-2 and LLaMA-3 ([DuoGPT](#ref-duogpt), abstract).

**Does activation sparsity let weights be removed, not just skipped?** Not in anything I found. Every method above skips weights per token; across many tokens, nearly every unit fires sometimes. Weights can be removed only for units that never fire, which `literature.md` §2.2 covers (dead ReLU units in OPT) and which SwiGLU models rarely have. Substill's own survey found that deleting MLP units costs Llama-3.2-1B far more than deleting single weights (67% against 96% of quality at 33% removed, `docs/junk.md`). I found no paper in which activation sparsification lets a trained LLM store fewer weights at equal quality.

**(c) Experiment: does k-WTA free weights?** Step 1, no training: on about 1M tokens of held-out text, threshold each MLP layer's hidden activations at the CATS level that gives 50% sparsity, and record each unit's firing frequency. Report how many units fire on fewer than 0.1% of tokens and what share of OBS saliency their `W_down` columns hold. Step 2, only if step 1 finds such units: run G70 with a per-layer top-k (k = 10–20% of units) in the MLP, compute `W_down`'s OBS Hessian on the sparse activations (the DuoGPT idea), remove units whose frequency stays below the floor during the pruning phase, and give their budget to the other rows, at equal stored weights. Keep it in `experiments/experience/` or its own folder; it is the "refine the topology from activation statistics during eval runs" idea with a concrete removal rule.

**(d) Estimate.** For size, about 10%. For speed, high: 50% activation sparsity at near-equal quality is routine in the literature, and it composes with weight sparsity. Cost: step 1 is minutes; step 2 is one more G70 run.

---

## 4. Dendritic computation: fewer, richer units?

**(a) Biology.**
- A CA1 pyramidal neuron's firing rate is well approximated by a two-layer network whose first layer is its dendritic branches, each a sigmoidal subunit, summed at the soma ([Poirazi, Brannon & Mel 2003](#ref-poirazi)). London and Häusser review the passive and active mechanisms behind this ([London & Häusser 2005](#ref-london)).
- Beniaguev, Segev and London fitted deep networks to a detailed layer 5 pyramidal neuron model at millisecond resolution ([Beniaguev et al. 2021](#ref-beniaguev); full text of the preprint read). With AMPA synapses only, a fully connected network with one hidden layer of 128 units fitted it. With NMDA synapses, it took a temporal convolutional network with 7 layers of 128 channels. A single dendritic branch with NMDA synapses needed 4 hidden units.
- Human layer 2/3 pyramidal dendrites fire graded calcium action potentials that let a single neuron classify linearly non-separable inputs such as XOR ([Gidon et al. 2020](#ref-gidon)).
- Inputs that carry related signals cluster on the same branch, where together they trigger dendritic spikes and plateau potentials ([Kastellakis & Poirazi 2019](#ref-kastellakis)). A model dendrite built as a binary tree of thresholded units, each with 2 inputs, solved MNIST better than a linear classifier and benefited from repeating the same input on several branches ([Jones & Kording](#ref-jones)).

**(b) Closest ML and measured results.**
- **Multiplicative units already won.** At equal parameters and compute (hidden width 3,072 for two-matrix FFNs, 2,048 for three-matrix gated ones), T5's heldout log-perplexity on C4 was 1.997 for ReLU, 1.960 for a bilinear unit with no nonlinearity at all, 1.944 for SwiGLU and 1.942 for GEGLU after 65,536 steps; after 524,288 steps, 1.677 for ReLU and 1.636 for SwiGLU ([Shazeer 2020](#ref-shazeer), full text read). A product of two projections is a dendrite-like interaction, and every model we compress uses it. Product units go back to [Durbin & Rumelhart 1989](#ref-durbin), whose follow-ups reported hard training.
- **Dendritic ANNs.** Networks with dendrite-like restricted input sampling and structured connectivity matched or beat standard networks on several image classification tasks with "significantly fewer trainable parameters" ([Chavlis & Poirazi 2025](#ref-chavlis), abstract; no numbers checked). Active-dendrite networks gate dendritic segments by context and use k-WTA, for multi-task and continual learning rather than compression ([Iyer et al. 2022](#ref-iyer)). Quadratic "dendritic integration" neurons improved CNNs on CIFAR and ImageNet ([Liu et al. 2024](#ref-dit)).
- **Richer per-edge nonlinearities in language models.** The Kolmogorov–Arnold Transformer is a vision model; a naive KAN substitution in ViT did not help, and a grouped rational design did ([KAT](#ref-kat)). A 2026 preprint reports parameter-matched KAN variants below a SwiGLU MLP on WikiText-103 and at 286M parameters ([Alves & Vicente 2026](#ref-kanlm), search summary only).

**What it implies for a trained transformer.** A dendritic neuron with B branches and one output is exactly B MLP units whose `W_down` columns are tied (one output direction, one scale per branch). So "fewer, richer units" becomes "tie `W_down` columns in groups", saving `d·f·(1 − 1/B)` parameters of each down projection. Gated MLPs already give each unit a two-branch multiplicative interaction.

**(c) Experiment: a gate, not a run.** Measure first: group each layer's MLP units by activation-weighted k-means on the direction of their `W_down` columns (weights `E[h_u²]`), give each unit a scalar, and compute the relative output error `E‖W_down h − W̃_down h‖² / E‖W_down h‖²` at B = 2 and 4. Compare it with substill's OBS error when pruning the same number of `W_down` parameters. Train only if tying wins.

**(d) Estimate.** Below 10%. In a 2,048-dimensional residual stream, 8,192 learned output directions are spread out by training, tying is a structured change, and structured changes have cost substill much more than unstructured ones. Cost of the gate: about an hour on one GPU or a CPU.

---

## 5. Sleep replay: what to train on

`literature_structural.md` §1.8 covers sleep downscaling, Homer1a, REM pruning of new spines and a wake/sleep prune schedule. This section adds the content of replay.

**(a) Biology.**
- Patterns of co-activity among hippocampal place cells during behaviour are re-expressed during the slow-wave sleep that follows ([Wilson & McNaughton 1994](#ref-wilson)).
- In complementary learning systems theory, the hippocampus learns new items fast and then replays them, interleaved with old material, so the neocortex can absorb structure gradually without catastrophic interference ([McClelland et al. 1995](#ref-cls)).
- Replay is prioritized. A model that orders memory access by "gain" (how much a replay would change behaviour, high after surprises) times "need" (how soon a state matters) reproduces the balance of forward and reverse replay seen in rats ([Mattar & Daw 2018](#ref-mattar)).
- Replay of internal representations generated by the network's own feedback connections, rather than stored inputs, gave strong continual-learning results without storing data ([van de Ven et al. 2020](#ref-vandeven)).

**(b) Closest ML and measured results.**
- LLM-QAT distils a quantized LLM on text sampled from the full-precision model itself (top-k sampling, the teacher's predictions as labels) and reports that this beats training on subsets of the original pretraining data; at W4A8KV8 it gains 3.0 and 1.4 points over the best post-training methods on LLaMA-7B and 30B ([Liu et al. 2023](#ref-llmqat), abstract and repository).
- On-policy distillation trains the student on its own samples with teacher token probabilities; averaged over T5 student sizes it gives 2.1, 1.7 and 1.9 times relative gains over the initial student on summarization, translation and arithmetic ([Agarwal et al. 2024](#ref-gkd)).
- Self-data distillation, where the dense model regenerates the fine-tuning data, kept 91.2% of Llama3.1-8B-Instruct's accuracy after removing 6 of 32 decoder blocks, against 81.7% with ordinary fine-tuning ([Thangarasa et al. 2024](#ref-selfdata)).
- Self-generated calibration text reduced overfitting of block reconstruction (`literature.md` §2.3, Shin et al.).
- A periodic ("cyclical") pruning schedule lets weights pruned by mistake in one cycle return in the next, with gains over gradual pruning mainly at high sparsity ([Srinivas et al. 2022](#ref-cyclical)); this complements the alternating schedule of `literature_structural.md` Algorithm 2.
- A point of theory: forward KL averaged over text sampled from the teacher is an unbiased estimate of the sequence-level KL from teacher to student, the quantity distillation is meant to minimise. Forward KL on C4 weights positions by C4's distribution instead. (This is my observation, not a cited result.)

**(c) Experiment: replay.** Same G70 recipe, equal tokens (about 12M), three data arms: C4 (baseline); teacher replay, 12M tokens pre-generated by the dense teacher at temperature 1, each prompted with the first 32 tokens of a C4 document to keep topics varied; and a 50/50 mix. Add one prioritized arm: keep a buffer of 2,000 recent sequences, fill half of each batch with fresh text and half with buffer sequences drawn with probability proportional to their current per-sequence KL (Mattar and Daw's "gain"). Put it in `experiments/replay/`.

**(d) Estimate.** About 30% that one arm beats G70 by more than the noise. Against it: a 0.5–1B base model's samples are less varied than C4, and WikiText-2 perplexity measures natural text, so perplexity may rise even if the benchmarks improve; prioritized replay can overfit hard sequences. Cost: generating 12M tokens once per teacher, roughly an hour with Hugging Face `generate` at batch 64 on one GPU (my estimate) and much less with vLLM.

---

## 6. Synaptic tagging, metaplasticity and consolidation: which weights to protect

`literature.md` §1.2 covers tag-and-capture, and `literature_structural.md` Algorithm 4 turns it into a two-key pruning rule. This section is about protecting the weights that survive while recovery changes the rest.

**(a) Biology.**
- Metaplasticity is a lasting change, induced by activity, in a synapse's ability to undergo later plasticity, without a change in its present strength ([Abraham & Bear 1996](#ref-abraham)).
- Cascade models give each synapse a chain of states that are progressively harder to change, linked by metaplastic transitions; they combine high storage capacity with long retention, which simple switch-like synapses cannot ([Fusi, Drew & Abbott 2005](#ref-fusi)).
- Benna and Fusi's model couples variables with different timescales inside each synapse. Memory capacity then grows almost linearly with the number of synapses, against the square root for simpler models, and memories decay roughly as one over the square root of their age ([Benna & Fusi 2016](#ref-benna), numbers from the preprint).
- The shared idea: synapses that carry important, old information become hard to change, and new learning goes to the plastic ones.

**(b) Closest ML and measured results.**
- Elastic weight consolidation adds a quadratic penalty that anchors each weight to its old value in proportion to its Fisher information ([Kirkpatrick et al. 2017](#ref-ewc)). Synaptic intelligence computes each weight's importance online from the path of training ([Zenke, Poole & Ganguli 2017](#ref-si)). Context-dependent gating of about 80% of units per task plus synaptic stabilization let networks learn 100 tasks with little forgetting ([Masse et al. 2018](#ref-masse)).
- For compression, the relevant result is that pruning loses knowledge-intensive accuracy first while perplexity hides it ([Jaiswal et al. 2024](#ref-kick)). My searches found no paper that applies EWC-style anchoring during recovery of a pruned LLM. (Fisher information as a *pruning* score is covered in `literature.md` §2.2; this is a different use.)

**(c) Experiment: consolidated recovery.** Compute the diagonal empirical Fisher `F_ij` of the dense teacher on 128 calibration sequences from a broad mix (the `mixed` set of `experiments/experience/`, kept disjoint from evaluation), normalised to mean 1 within each layer. During G70's distillation, add `λ Σ_kept F_ij (W_ij − W⁰_ij)²` over the surviving weights, with `W⁰` the teacher's values and λ swept over three values spanning two decades relative to the KL loss. A metaplastic variant scales each weight's Adam step by `1/(1 + αF_ij)` instead of adding a penalty.

**(d) Estimate.** About 15–20%. Distillation already pulls the student toward the teacher's function, and with a peak learning rate of 1e-5 for 3,000 steps the weights do not drift far. It might lift the benchmarks a little where perplexity gains did not transfer. Cost: one backward pass per calibration sequence (13 s on Llama-3.2-1B, `topology/README.md`) and one extra tensor per weight matrix.

---

## 7. Neural reuse and weight sharing

**(a) Biology.**
- Neocortex repeats a basic circuit pattern across areas, with area- and species-specific modifications; features are repurposed rather than invented anew ([Harris & Shepherd 2015](#ref-harris)). This qualifies the older "canonical microcircuit" idea.
- Neural reuse: circuits evolved or developed for one purpose are recruited for others, often without losing the first use, sometimes only by forming new functional connections ([Anderson 2010](#ref-anderson)).
- The Thousand Brains framework proposes that every cortical column builds complete models of objects using grid-cell-like location signals ([Hawkins et al. 2019](#ref-hawkins)). It is a theory, not a measurement.
- The template is shared; what differs between areas is connectivity, inputs and modulation.

**(b) Closest ML and measured results.**
- **Trained in, sharing works.** ALBERT-base has 12M parameters, 89% fewer than BERT-base, from factorized embeddings plus sharing all layers. In its ablation, sharing everything cost about 1.5–2.5 average points, mostly from sharing the FFN; sharing only attention cost little ([Lan et al. 2020](#ref-albert); ablation numbers from a search summary). Universal Transformers tie all layers and apply them repeatedly ([Dehghani et al. 2019](#ref-ut)). MoEUT, a shared-layer transformer with mixture-of-experts attention and FFN, slightly outperformed standard transformers on language modelling with less compute and memory ([Csordás et al. 2024](#ref-moeut)). MobileLLM's sharing of adjacent blocks added 0.7 and 0.8 points at 125M and 350M with no added parameters ([Liu et al. 2024](#ref-mobilellm)).
- **Converted after training, sharing is expensive.** Relaxed Recursive Transformers turn Gemma 2B into a model that loops shared blocks, with per-layer LoRA initialised from an SVD of each layer's difference from the shared weights ([Bae et al. 2025](#ref-rrt), full text read in part). The recursive Gemma 1B without LoRA averaged 51.7 on seven few-shot tasks after 15B tokens of uptraining, against 61.7 for Gemma 2B (60.1 after the same uptraining). A rank-512 version, about 1.6B parameters, reached 58.4 after 60B tokens with distillation. DeltaLLM shares blocks and trains low-rank deltas with 30–40M tokens of distillation: 12% fewer parameters at 90% of the base model's performance on Phi-3.5 and Llama-3.2, better than ShortGPT, SliceGPT and LaCo at equal parameters ([Mikaelyan et al. 2025](#ref-deltallm), abstract). Basis Sharing is in `literature.md` §2.4.
- Against substill's own number (96% of quality at 33% removed, unstructured, `docs/junk.md`), post-hoc sharing loses several times more quality per parameter removed.

**(c) Experiment: a gate, not a run.** For each pair of layers within four of each other, align MLP units by Hungarian matching on activation correlation (units can be permuted without changing the function), then measure the share of `‖W_ℓ‖²` that `W_ℓ'` fails to explain with a per-row scale, and the share left after an OBS-sparse delta at 30% density. If more than half the energy remains for every pair, stop. Otherwise distil a tied-pair model with sparse per-layer deltas at G70's total non-zeros.

**(d) Estimate.** Below 5% to beat G70 at 12M tokens. Cost of the gate: about an hour.

---

## 8. Neuromodulation and gain control

**(a) Biology.**
- The anatomical connectome is a minimal structure, and the neuromodulatory environment constructs the functional circuits that produce behaviour ([Marder 2012](#ref-marder2012)). Each wiring diagram holds several circuits, some active and some latent at any time ([Bargmann 2012](#ref-bargmann)). The crab stomatogastric ganglion, with 26–30 neurons, is modulated by 15–20 substances *(from a search summary; other sources say more than 20)*.
- Gain modulation, a multiplicative change of a neuron's response, is a widespread way for cortical neurons to combine signals ([Salinas & Thier 2000](#ref-salinas), abstract not read).
- In recurrent network models with fixed connectivity, changing only neuronal gains reorganized activity and the resulting muscle output; a small number of modulatory units, trained by a reward rule, could steer the high-dimensional activity, and new movements could be assembled from learned gain patterns ([Stroud et al. 2018](#ref-stroud)).

**(b) Closest ML and measured results.**
- (IA)³ rescales keys, values and FFN activations with learned vectors and outperformed full fine-tuning in few-shot settings while updating up to 10,000 times fewer parameters ([Liu et al. 2022](#ref-ia3)). LoRA adds trainable low-rank matrices to frozen weights, cutting trainable parameters by 10,000 times on GPT-3 at equal quality ([Hu et al. 2021](#ref-lora)). Hypernetworks generate a network's weights from a smaller network and reached respectable CIFAR-10 accuracy with fewer learnable parameters ([Ha, Dai & Le 2017](#ref-hypernet); table not extracted).
- In compression, modulators appear as per-layer adapters on shared weights (§7) and as bias-and-LayerNorm-only retraining, which matches full retraining at moderate sparsity (PERP, `literature_structural.md` §3.5).
- The neuromodulation lesson is "one wiring, many modes". It saves parameters when one model must serve many contexts. A single language model has one mode, and per-unit gains are redundant with trainable weights and with the row scaling inside substill's refit.

**(c) Experiment: diagnostic only.** Recover the one-shot 70% model by training only per-unit gains (one scalar per MLP unit and per attention head output) plus norms, then compare with full recovery. The gap says how much of what pruning loses is a rescaling problem.

**(d) Estimate.** About 5% for size. Cost: one short run.

---

## 9. Redundancy and degeneracy

**(a) Biology.**
- Degeneracy is the capacity of structurally different elements to perform the same function, and it is found at every level of biological organization ([Edelman & Gally 2001](#ref-edelman)).
- Prinz, Bucher and Marder simulated more than 20 million versions of a three-cell pyloric network by varying synaptic strengths and intrinsic properties; widely different parameter sets produced the same triphasic rhythm ([Prinz et al. 2004](#ref-prinz); a secondary review counts about 4 million working networks, *unverified*).
- In 17 systems-biology models, parameter sensitivities were spread evenly on a log scale over more than six decades in all but one: a few stiff directions and many sloppy ones ([Gutenkunst et al. 2007](#ref-gutenkunst)).

**(b) Closest ML and measured results.**
- RoBERTa reaches 90% of full fine-tuning on MRPC by training 200 parameters projected randomly into the full space, and larger models have lower intrinsic dimension ([Aghajanyan et al. 2021](#ref-aghajanyan)).
- Once pruned LLMs are repaired by local reconstruction, the gaps between pruning criteria shrink as models grow, and reconstruction matches full retraining with over an order of magnitude less data ([Wagner et al. 2025](#ref-freelunch), abstract). This is Phase 1's result in another lab.
- Unit merging and folding are in `literature.md` §2.4.

**What it implies.** Many masks are nearly equivalent, so more effort on per-weight criteria is unlikely to pay. Quality is set by the function, so the objective (distillation) and the refit matter more than which weights go. Sloppy directions absorb pruning damage, which is what the OBS refit exploits within a row.

**(c) Experiment: a check, not a run.** Compare the final masks of `oneshot` and `gradual` at 70%. If they overlap by less than half and still reach similar quality, the search for better criteria is finished and effort should move to objectives, bits and data (§§1, 2, 5).

**(d) Estimate.** Not applicable. Cost: minutes.

---

## 10. Wiring economy: small-world and modular structure

`literature.md` §1.7 covers wiring-cost minimisation and small-world economics (Bullmore & Sporns, Chklovskii, Achterberg, BIMT).

**(a) Biology.**
- Rearranging the 95 areas of macaque cortex could cut total wiring by 32%, and rearranging *C. elegans* neurons by 48%. The layouts are not wiring-minimal because long-distance connections, which shorten processing paths, are kept ([Kaiser & Hilgetag 2006](#ref-kaiser)).
- Pretrained transformers develop modular "functional experts", clusters of neurons whose perturbation affects one function; the modules stabilize early, around 15% of pretraining, before individual neurons do ([Zhang et al. 2023](#ref-modularity)).

**(b) Closest ML and measured results.**
- Treating networks as relational graphs, accuracy is a smooth function of clustering coefficient and path length, with a sweet spot (trained from scratch) ([You et al. 2020](#ref-you)).
- Structured sparsity costs quality at equal non-zeros in LLMs. Llama-2-7B at 50% unstructured with SparseGPT is around 6.5 WikiText-2 perplexity (`literature.md` §2.2), against about 10.4 at 2:4 (`literature_structural.md` §3.5); these come from different papers' pipelines. No N:M method was satisfactory on the knowledge-intensive suite of [Jaiswal et al. 2024](#ref-kick).
- Structure buys speed: block movement pruning gave 2.69 times faster SQuAD inference for 1 point of F1 ([Lagunas et al. 2021](#ref-block), numbers from a secondary summary); Monarch matrices trained GPT-2 2 times faster at equal perplexity ([Dao et al. 2022](#ref-monarch)).

**(c) Experiment.** None for size. If speed matters later: cluster MLP units by co-activation, permute, and compare block-diagonal-plus-sparse masks with G70 at equal non-zeros. Expect a loss.

**(d) Estimate.** Below 5% for size.

---

## 11. Genomic bottleneck and random expansion (added)

**(a) Biology.**
- The genome is far too small to specify every synapse, so it must encode wiring rules; Zador calls this the "genomic bottleneck" ([Zador 2019](#ref-zador)).
- Shuvaev et al. trained a small "genomic network" that maps a pair of binary neuron labels to a connection weight ([Shuvaev et al. 2024](#ref-shuvaev), full text read). A two-layer MNIST network of 636,010 parameters compressed 322 times kept 94% accuracy before any training (98% fully trained), and 1,038 times kept 79%. A 1.37M-parameter CIFAR-10 CNN compressed 92 times kept 76% (89% trained). A BeamRider agent compressed 492 times played nearly perfectly from the first episode.
- In the fly mushroom body, Kenyon cells receive random subsets of their inputs; the dimension of the expanded representation is maximized at about the observed number of inputs per cell ([Litwin-Kumar et al. 2017](#ref-litwinkumar)).

**(b) Closest ML and measured results.** SeedLM stores each block of weights as a few coefficients on vectors generated from a pseudo-random seed; data-free, it keeps about 97.9% of Llama-3-70B's zero-shot accuracy at 4 bits and does well at 3 bits ([Shafipour et al. 2025](#ref-seedlm)). Hypernetworks are in §8. Nothing I found compresses an LLM by generated weights much below 3 bits per weight at good quality.

**(c) Experiment.** Not ranked. Seed coding could replace the quantizer in §1, but at 4 bits it is not expected to beat quantization-aware distillation and it adds complexity.

**(d) Estimate.** About 5%.

---

## 12. Considered and dropped

- **Short-term plasticity and fast weights.** These map onto attention state and the KV cache, not stored weights.
- **Adult neurogenesis.** It adds units; growing networks are covered by NeST and grow-then-prune in `literature.md` §2.1.
- **Dale's law and excitation–inhibition balance.** They constrain signs, and I found nothing linking them to fewer weights.
- **Divisive normalization.** It is already present as RMSNorm; folded into §3.

---

## Ranked experiments

Every arm uses G70's data, steps, batch, learning rate and evaluation, on Qwen2.5-0.5B and Llama-3.2-1B, with results recorded against G70 rerun in the same job. As before, the pass rule is fixed before the run, and each experiment lives in its own folder so a failure cannot leak into a working recipe.

**1. Bits, not synapses: quantize the survivors** (`experiments/quantal/`; §1). Run G70, then add 4-bit fake quantization of the kept weights (group 128, ranges over kept weights only, mask re-applied after quantizing) for the last 40% of the same 3,000 steps, using `QuantizedLinear` from `substill/compression/quantization.py`. Also run dense Q4, dense Q3, G30 + Q4 and G50 + Q4 with the same steps. Count bits per original weight including mask, scales and zero points, and plot quality against bits. **Pass:** G70 + Q4 keeps G70's quality within 1.5 points and its perplexity within 5% on both models, which makes it about 2.6 times smaller than G70 at equal quality. Separately, sparsity earns a place on top of quantization only if G50 + Q4 beats Q3 by more than 1.5 points on both models at about equal bits.

**2. Predict, then prune the residual** (`experiments/predictive/`; §2). Split each linear layer into an activation-aware low-rank part (κ = 10%, 20%, 30% of the kept budget) and a sparse part fitted by substill's OBS prune and refit on the residual; alternate three times; then run G70's gradual schedule on the sparse part with the low-rank factors trained. Total parameters equal G70's non-zeros. Run at 70% and at 50%. **Pass:** at 70%, more than 1.5 points of quality over G70 on both models with perplexity no worse. A pass at 50% only is recorded as a moderate-sparsity result and does not count against the 70% rule.

**3. Replay: distil on teacher-generated and loss-prioritized text** (`experiments/replay/`; §5). Pre-generate 12M tokens from the dense teacher (temperature 1, prompts of 32 C4 tokens). Arms at equal tokens: C4 (G70), teacher replay, a 50/50 mix, and C4 with a 2,000-sequence buffer from which half of each batch is redrawn with probability proportional to current per-sequence KL. **Pass:** one arm beats G70 by more than 1.5 points on both models with WikiText-2 perplexity no worse.

**4. Consolidated recovery** (`experiments/consolidate/`; §6). Compute the teacher's diagonal empirical Fisher on 128 sequences of the `mixed` calibration set, normalised per layer. Add `λ Σ_kept F_ij (W_ij − W⁰_ij)²` to G70's loss for three values of λ, plus a metaplastic arm that scales each weight's Adam step by `1/(1 + αF_ij)`. **Pass:** more than 1.5 points of quality over G70 on both models with perplexity no worse, at the best λ chosen on Qwen2.5-0.5B and then applied unchanged to Llama-3.2-1B.

**5. Does activation sparsity free weights?** (`experiments/experience/` or its own folder; §3). Step 1, no training: threshold MLP activations at the CATS level for 50% sparsity on 1M held-out tokens and count units that fire on fewer than 0.1% of tokens, with their share of `W_down` OBS saliency. Step 2, only if step 1 finds at least 5% of units below the floor in most layers: G70 with a per-layer top-k MLP, `W_down`'s Hessian taken on the sparse activations, and removal of persistently silent units with their budget returned to the other rows. **Pass:** at G70's quality (within 1.5 points, perplexity no worse) it stores at least 10% fewer weights than G70, that is, at least 73% removed. A run that matches G70 at equal weights with 50% activation sparsity is recorded as a speed result, not a size result.

**Cheap gates to run alongside, not ranked:** the dendritic `W_down` tying measurement (§4), the cross-layer sharing measurement (§7) and the mask-overlap check (§9). Each takes about an hour and decides whether its idea deserves a training run.

---

## Things I could not verify or did not find

- I found no paper that applies EWC-style anchoring during recovery of a pruned LLM (§6), no paper that shows activation sparsification letting a trained LLM store fewer weights (§3), and no dendrite-inspired transformer language model (§4). They may exist under names I did not search.
- OATS reports perplexity and zero-shot results only at 30–50%, and the 70% sparse-plus-low-rank numbers come from HASSLE-free's table; the comparison with substill's 70% number uses a different model version and pipeline.
- Lennie (2003): the "fewer than 1%" wording is from the paper; the curve behind it was not checked.
- Attwell & Laughlin (2001): the 50% and 21% energy shares come from a citing paper's summary.
- Prinz et al. (2004): the count of about 4 million working networks comes from a secondary review.
- Stomatogastric ganglion counts (26–30 neurons, 15–20 modulators) come from a search summary and disagree with the commonly quoted "more than 20".
- Branco et al. (2008): the coefficient of variation of 0.61 comes from a search summary, and the title is from memory.
- O'Connor et al. (2005): title from memory; only the PDF link was found.
- Jones & Kording: I found the arXiv preprint "Can single neurons solve MNIST?"; that the journal version is titled "Might a single neuron solve interesting machine learning problems through successive computations on its dendritic tree?" (Neural Computation, 2021) is *unverified*.
- ALBERT's ablation numbers, MobileLLM's +0.7/+0.8, Q-Sparse's 40%, DeltaLLM's 12%/90%, LLM-QAT's comparison with real data and DuoGPT's 9.17% come from abstracts or search summaries.
- Allen-Zhu & Li: a third-party figure of 0.7 bits per parameter at int4 was not found in the primary paper and is not used.
- Chavlis & Poirazi: the size of the parameter saving was not available in the abstract.
- The KAN language-model preprint (Alves & Vicente 2026): numbers not seen.
- Block movement pruning's 2.69× speedup comes from a secondary summary.
- HyperNetworks: the CIFAR-10 table could not be extracted.
- SqueezeLLM's venue (ICML 2024) is from memory; the arXiv record was checked.
- Salinas & Thier (2000): only citation records were found; the abstract was not read.
- Litwin-Kumar et al. (2017): the often-quoted "about 7 inputs per Kenyon cell" was not found in the snippets and is not used.
- The bit counts in §1, the generation-time estimate in §5 and all probability estimates are my own arithmetic or judgement, not measurements.

---

## References

New references only; for anything else see `topology/literature.md` and `topology/literature_structural.md`.

### Neuroscience and theory

- <a id="ref-abraham"></a>Abraham, W. C., Bear, M. F. (1996). Metaplasticity: the plasticity of synaptic plasticity. *Trends in Neurosciences* 19, 126–130. https://www.scilit.net/publications/fcd25cb5d1bf719400d3b37e0c9f4381
- <a id="ref-anderson"></a>Anderson, M. L. (2010). Neural reuse: a fundamental organizational principle of the brain. *Behavioral and Brain Sciences* 33, 245–266. https://pubmed.ncbi.nlm.nih.gov/20964882/
- <a id="ref-attwell"></a>Attwell, D., Laughlin, S. B. (2001). An energy budget for signaling in the grey matter of the brain. *J. Cerebral Blood Flow & Metabolism* 21, 1133–1145. https://pubmed.ncbi.nlm.nih.gov/11598490/
- <a id="ref-bargmann"></a>Bargmann, C. I. (2012). Beyond the connectome: how neuromodulators shape neural circuits. *BioEssays* 34, 458–465. https://pubmed.ncbi.nlm.nih.gov/22396302/
- <a id="ref-bartol"></a>Bartol, T. M., et al. (2015). Nanoconnectomic upper bound on the variability of synaptic plasticity. *eLife* 4, e10778. https://elifesciences.org/articles/10778
- <a id="ref-beniaguev"></a>Beniaguev, D., Segev, I., London, M. (2021). Single cortical neurons as deep artificial neural networks. *Neuron* 109, 2727–2739. https://cris.huji.ac.il/en/publications/single-cortical-neurons-as-deep-artificial-neural-networks/ (numbers from the full text of the preprint, https://www.biorxiv.org/content/10.1101/613141v1.full.pdf)
- <a id="ref-benna"></a>Benna, M. K., Fusi, S. (2016). Computational principles of synaptic memory consolidation. *Nature Neuroscience* 19, 1697–1706. Preprint: https://arxiv.org/abs/1507.07580v1
- <a id="ref-branco2008"></a>Branco, T., Staras, K., Darcy, K. J., Goda, Y. (2008). Local dendritic activity sets release probability at hippocampal synapses. *Neuron* 59. https://synapseweb.clm.utexas.edu/sites/default/files/synapseweb/files/2008neuronbrancogodalocaldendriticactivitysetsreleaseprob.pdf (title and author list *unverified*; see also Branco, T., Staras, K. (2009), The probability of neurotransmitter release: variability and feedback control at single synapses, *Nature Reviews Neuroscience* 10, 373–383, https://www.doi.org/10.1038/NRN2634)
- <a id="ref-carandini"></a>Carandini, M., Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nature Reviews Neuroscience* 13, 51–62. https://pmc.ncbi.nlm.nih.gov/articles/PMC3273486
- <a id="ref-cls"></a>McClelland, J. L., McNaughton, B. L., O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review* 102, 419–457. https://pubmed.ncbi.nlm.nih.gov/7624455/
- <a id="ref-edelman"></a>Edelman, G. M., Gally, J. A. (2001). Degeneracy and complexity in biological systems. *PNAS* 98, 13763–13768. https://pmc.ncbi.nlm.nih.gov/articles/PMC61115
- <a id="ref-fusi"></a>Fusi, S., Drew, P. J., Abbott, L. F. (2005). Cascade models of synaptically stored memories. *Neuron* 45, 599–611. https://pure.psu.edu/en/publications/cascade-models-of-synaptically-stored-memories/
- <a id="ref-gidon"></a>Gidon, A., et al. (2020). Dendritic action potentials and computation in human layer 2/3 cortical neurons. *Science* 367, 83–87. https://zenodo.org/record/3758325
- <a id="ref-gutenkunst"></a>Gutenkunst, R. N., et al. (2007). Universally sloppy parameter sensitivities in systems biology models. *PLoS Computational Biology* 3, e189. https://pmc.ncbi.nlm.nih.gov/articles/PMC2000971
- <a id="ref-harris"></a>Harris, K. D., Shepherd, G. M. G. (2015). The neocortical circuit: themes and variations. *Nature Neuroscience* 18, 170–181. https://pmc.ncbi.nlm.nih.gov/articles/PMC4889215
- <a id="ref-hawkins"></a>Hawkins, J., Lewis, M., Klukas, M., Purdy, S., Ahmad, S. (2019). A framework for intelligence and cortical function based on grid cells in the neocortex. *Frontiers in Neural Circuits* 12, 121. https://pmc.ncbi.nlm.nih.gov/articles/PMC6336927
- <a id="ref-jones"></a>Jones, I. S., Kording, K. P. (2020). Can single neurons solve MNIST? The computational power of biological dendritic trees. arXiv:2009.01269. https://arxiv.org/abs/2009.01269v1 (journal version *unverified*)
- <a id="ref-kaiser"></a>Kaiser, M., Hilgetag, C. C. (2006). Nonoptimal component placement, but short processing paths, due to long-distance projections in neural systems. *PLoS Computational Biology* 2, e95. https://pmc.ncbi.nlm.nih.gov/articles/PMC1513269
- <a id="ref-kastellakis"></a>Kastellakis, G., Poirazi, P. (2019). Synaptic clustering and memory formation. *Frontiers in Molecular Neuroscience* 12, 300. https://pmc.ncbi.nlm.nih.gov/articles/PMC6908852
- <a id="ref-lennie"></a>Lennie, P. (2003). The cost of cortical computation. *Current Biology* 13, 493–497. https://www2.bcs.rochester.edu/sites/plennie/pdfs/Lennie03a.pdf
- <a id="ref-levybaxter"></a>Levy, W. B., Baxter, R. A. (2002). Energy-efficient neuronal computation via quantal synaptic failures. *J. Neuroscience* 22, 4746–4755. https://pmc.ncbi.nlm.nih.gov/articles/PMC6758790
- <a id="ref-litwinkumar"></a>Litwin-Kumar, A., Harris, K. D., Axel, R., Sompolinsky, H., Abbott, L. F. (2017). Optimal degrees of synaptic connectivity. *Neuron* 93, 1153–1164. https://pmc.ncbi.nlm.nih.gov/articles/PMC5379477
- <a id="ref-london"></a>London, M., Häusser, M. (2005). Dendritic computation. *Annual Review of Neuroscience* 28, 503–532. https://cris.huji.ac.il/en/publications/dendritic-computation/
- <a id="ref-marder2012"></a>Marder, E. (2012). Neuromodulation of neuronal circuits: back to the future. *Neuron* 76, 1–11. https://pubmed.ncbi.nlm.nih.gov/23040802/
- <a id="ref-mattar"></a>Mattar, M. G., Daw, N. D. (2018). Prioritized memory access explains planning and hippocampal replay. *Nature Neuroscience* 21, 1609–1617. https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620
- <a id="ref-oconnor"></a>O'Connor, D. H., Wittenberg, G. M., Wang, S. S.-H. (2005). Graded bidirectional synaptic plasticity is composed of switch-like unitary events. *PNAS*. https://itb.biologie.hu-berlin.de/%7Ekempter/Hippocampus_Journal_Club/Articles/oconnor05.pdf (title and authors from memory, *unverified*)
- <a id="ref-olshausen"></a>Olshausen, B. A., Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature* 381, 607–609. https://www.doi.org/10.1038/381607A0
- <a id="ref-petersen"></a>Petersen, C. C. H., Malenka, R. C., Nicoll, R. A., Hopfield, J. J. (1998). All-or-none potentiation at CA3–CA1 synapses. *PNAS* 95, 4732–4737. https://pmc.ncbi.nlm.nih.gov/articles/PMC22559
- <a id="ref-poirazi"></a>Poirazi, P., Brannon, T., Mel, B. W. (2003). Pyramidal neuron as two-layer neural network. *Neuron* 37, 989–999. https://bibbase.org/network/publication/poirazi-brannon-mel-pyramidalneuronastwolayerneuralnetwork-2003 (model: https://modeldb.science/20212)
- <a id="ref-prinz"></a>Prinz, A. A., Bucher, D., Marder, E. (2004). Similar network activity from disparate circuit parameters. *Nature Neuroscience* 7, 1345–1352. https://www.nature.com/articles/nn1352
- <a id="ref-raoballard"></a>Rao, R. P. N., Ballard, D. H. (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience* 2, 79–87. https://pubmed.ncbi.nlm.nih.gov/10195184/
- <a id="ref-salinas"></a>Salinas, E., Thier, P. (2000). Gain modulation: a major computational principle of the central nervous system. *Neuron* 27, 15–21. https://modeldb.science/citations/20425 (citation record only)
- <a id="ref-samavat"></a>Samavat, M., Bartol, T. M., Harris, K. M., Sejnowski, T. J. (2024). Synaptic information storage capacity measured with information theory. *Neural Computation*. https://pubmed.ncbi.nlm.nih.gov/38658027/
- <a id="ref-shuvaev"></a>Shuvaev, S., Lachi, D., Koulakov, A., Zador, A. (2024). Encoding innate ability through a genomic bottleneck. *PNAS* 121, e2409160121. https://pmc.ncbi.nlm.nih.gov/articles/PMC11420173/ (full text read)
- <a id="ref-srinivasan"></a>Srinivasan, M. V., Laughlin, S. B., Dubs, A. (1982). Predictive coding: a fresh view of inhibition in the retina. *Proc. Royal Society B* 216, 427–459. https://scilit.com/publications/01f8ff87fc544b1804a208c3b55ddbd4
- <a id="ref-stroud"></a>Stroud, J. P., Porter, M. A., Hennequin, G., Vogels, T. P. (2018). Motor primitives in space and time via targeted gain modulation in cortical networks. *Nature Neuroscience* 21, 1774–1783. https://www.repository.cam.ac.uk/handle/1810/288014
- <a id="ref-wilson"></a>Wilson, M. A., McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. *Science* 265, 676–679. https://pubmed.ncbi.nlm.nih.gov/8036517/
- <a id="ref-zador"></a>Zador, A. M. (2019). A critique of pure learning and what artificial neural networks can learn from animal brains. *Nature Communications* 10, 3770. https://pmc.ncbi.nlm.nih.gov/articles/PMC6704116

### Machine learning

- <a id="ref-gkd"></a>Agarwal, R., et al. (2024). On-policy distillation of language models: learning from self-generated mistakes. *ICLR 2024*. https://arxiv.org/abs/2306.13649
- <a id="ref-aghajanyan"></a>Aghajanyan, A., Gupta, S., Zettlemoyer, L. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. *ACL 2021*. https://aclanthology.org/2021.acl-long.568
- <a id="ref-ahmad"></a>Ahmad, S., Scheinkman, L. (2019). How can we be so dense? The benefits of using highly sparse representations. arXiv:1903.11257. https://arxiv.org/abs/1903.11257v1
- <a id="ref-allenzhu"></a>Allen-Zhu, Z., Li, Y. (2025). Physics of language models: Part 3.3, knowledge capacity scaling laws. *ICLR 2025*. https://arxiv.org/abs/2404.05405v1 (slides: https://iclr.cc/media/iclr-2025/Slides/30313.pdf)
- <a id="ref-kanlm"></a>Alves, Vicente (2026). Kolmogorov–Arnold networks for small language models. arXiv:2607.15525. https://arxiv.org/abs/2607.15525 (search summary only; first names not recorded)
- <a id="ref-rrt"></a>Bae, S., et al. (2025). Relaxed recursive transformers: effective parameter sharing with layer-wise LoRA. *ICLR 2025*. https://arxiv.org/html/2410.20672v2 (full text read in part)
- <a id="ref-chavlis"></a>Chavlis, S., Poirazi, P. (2025). Dendrites endow artificial neural networks with accurate, robust and parameter-efficient learning. *Nature Communications* 16. https://arxiv.org/abs/2404.03708
- <a id="ref-moeut"></a>Csordás, R., Irie, K., Schmidhuber, J., Potts, C., Manning, C. D. (2024). MoEUT: mixture-of-experts universal transformers. *NeurIPS 2024*. https://arxiv.org/abs/2405.16039v2
- <a id="ref-monarch"></a>Dao, T., et al. (2022). Monarch: expressive structured matrices for efficient and accurate training. *ICML 2022*. https://proceedings.mlr.press/v162/dao22a.html
- <a id="ref-ut"></a>Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., Kaiser, Ł. (2019). Universal transformers. *ICLR 2019*. https://arxiv.org/abs/1807.03819v3
- <a id="ref-dettmers"></a>Dettmers, T., Zettlemoyer, L. (2023). The case for 4-bit precision: k-bit inference scaling laws. *ICML 2023*. https://proceedings.mlr.press/v202/dettmers23a.html
- <a id="ref-duogpt"></a>DuoGPT: training-free dual sparsity through activation-aware pruning in LLMs (2025). *NeurIPS 2025*. arXiv:2506.20194. https://arxiv.org/abs/2506.20194 (abstract only; authors not recorded)
- <a id="ref-durbin"></a>Durbin, R., Rumelhart, D. E. (1989). Product units: a computationally powerful and biologically plausible extension to backpropagation networks. *Neural Computation* 1, 133–142. https://mlanthology.org/neco/1989/durbin1989neco-product
- <a id="ref-quantnoise"></a>Fan, A., Stock, P., Graham, B., Grave, E., Gribonval, R., Jégou, H., Joulin, A. (2021). Training with quantization noise for extreme model compression. *ICLR 2021*. https://arxiv.org/abs/2004.07320v3
- <a id="ref-sparsegpt"></a>Frantar, E., Alistarh, D. (2023). SparseGPT: massive language models can be accurately pruned in one-shot. *ICML 2023*. https://arxiv.org/abs/2301.00774 (joint quantization claim from the abstract)
- <a id="ref-hypernet"></a>Ha, D., Dai, A., Le, Q. V. (2017). HyperNetworks. *ICLR 2017*. https://arxiv.org/abs/1609.09106
- <a id="ref-harma"></a>Harma, S. B., Chakraborty, A., Kostenok, E., et al. (2025). Effective interplay between sparsity and quantization: from theory to practice. *ICLR 2025*. https://arxiv.org/abs/2405.20935v2
- <a id="ref-lora"></a>Hu, E. J., et al. (2021). LoRA: low-rank adaptation of large language models. arXiv:2106.09685 (ICLR 2022 per common citation; venue *unverified*). https://arxiv.org/abs/2106.09685
- <a id="ref-hunter"></a>Hunter, K. L., Spracklen, L., Ahmad, S. (2022). Two sparsities are better than one: unlocking the performance benefits of sparse–sparse networks. *Neuromorphic Computing and Engineering* 2, 034004. https://arxiv.org/pdf/2112.13896
- <a id="ref-iyer"></a>Iyer, A., Grewal, K., Velu, A., Souza, L. O., Forest, J., Ahmad, S. (2022). Avoiding catastrophe: active dendrites enable multi-task learning in dynamic environments. *Frontiers in Neurorobotics* 16, 846219. https://arxiv.org/abs/2201.00042v2
- <a id="ref-kick"></a>Jaiswal, A., et al. (2024). Compressing LLMs: the truth is rarely pure and never simple. *ICLR 2024*. https://arxiv.org/abs/2310.01382v2
- <a id="ref-kat"></a>Kolmogorov–Arnold Transformer (2025). *ICLR 2025*. https://arxiv.org/abs/2409.10594 (authors not recorded)
- <a id="ref-squeezellm"></a>Kim, S., et al. SqueezeLLM: dense-and-sparse quantization. arXiv:2306.07629. https://arxiv.org/abs/2306.07629v4 (venue *unverified*)
- <a id="ref-ewc"></a>Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS* 114, 3521–3526. https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101
- <a id="ref-kuzmin"></a>Kuzmin, A., Nagel, M., van Baalen, M., Behboodi, A., Blankevoort, T. (2023). Pruning vs quantization: which is better? *NeurIPS 2023*. https://arxiv.org/html/2307.02973v2
- <a id="ref-block"></a>Lagunas, F., Charlaix, E., Sanh, V., Rush, A. M. (2021). Block pruning for faster transformers. *EMNLP 2021*. https://aclanthology.org/2021.emnlp-main.829
- <a id="ref-albert"></a>Lan, Z., et al. (2020). ALBERT: a lite BERT for self-supervised learning of language representations. *ICLR 2020*. https://arxiv.org/abs/1909.11942
- <a id="ref-cats"></a>Lee, J.-Y., Lee, D., Zhang, G., Tiwari, M., Mirhoseini, A. (2024). CATS: contextually-aware thresholding for sparsity in large language models. *COLM 2024*. https://arxiv.org/abs/2404.08763
- <a id="ref-lazy"></a>Li, Z., et al. (2023). The lazy neuron phenomenon: on emergence of activation sparsity in transformers. *ICLR 2023*. https://arxiv.org/abs/2210.06313
- <a id="ref-dit"></a>Liu, C., Ma, J., Li, S., Zhou, D. (2024). Dendritic integration inspired artificial neural networks capture data correlation. *NeurIPS 2024*. https://proceedings.neurips.cc/paper_files/paper/2024/hash/90b31ad371165eaac2dc6de8993fded7-Abstract.html
- <a id="ref-ia3"></a>Liu, H., et al. (2022). Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning. *NeurIPS 2022*. https://arxiv.org/abs/2205.05638
- <a id="ref-teal"></a>Liu, J., et al. (2025). Training-free activation sparsity in large language models (TEAL). *ICLR 2025*. https://arxiv.org/abs/2408.14690
- <a id="ref-dejavu"></a>Liu, Z., et al. (2023). Deja Vu: contextual sparsity for efficient LLMs at inference time. *ICML 2023*. https://proceedings.mlr.press/v202/liu23am.html
- <a id="ref-llmqat"></a>Liu, Z., et al. (2023). LLM-QAT: data-free quantization aware training for large language models. *Findings of ACL 2024*. https://arxiv.org/abs/2305.17888
- <a id="ref-mobilellm"></a>Liu, Z., et al. (2024). MobileLLM: optimizing sub-billion parameter language models for on-device use cases. *ICML 2024*. https://proceedings.mlr.press/v235/liu24ce.html
- <a id="ref-hassle"></a>Makni, M., Behdin, K., Xu, Z., Ponomareva, N., Mazumder, R. (2025). HASSLE-free: a unified framework for sparse plus low-rank matrix decomposition for LLMs. arXiv:2502.00899. https://arxiv.org/html/2502.00899v1 (full text read in part)
- <a id="ref-masse"></a>Masse, N. Y., Grant, G. D., Freedman, D. J. (2018). Alleviating catastrophic forgetting using context-dependent gating and synaptic stabilization. *PNAS* 115, E10467–E10475. https://pmc.ncbi.nlm.nih.gov/articles/PMC6217392
- <a id="ref-deltallm"></a>Mikaelyan, L., et al. (2025). DeltaLLM: compress LLMs with low-rank deltas between shared weights. arXiv:2501.18596. https://arxiv.org/abs/2501.18596v2
- <a id="ref-relu"></a>Mirzadeh, I., et al. (2024). ReLU strikes back: exploiting activation sparsity in large language models. *ICLR 2024*. https://arxiv.org/abs/2310.04564
- <a id="ref-sparsellamaq"></a>Neural Magic (2024). Sparse-Llama-3.1-8B-ultrachat_200k-2of4-quantized.w4a16 model card. https://huggingface.co/neuralmagic/Sparse-Llama-3.1-8B-ultrachat_200k-2of4-quantized.w4a16
- <a id="ref-seedlm"></a>Shafipour, R., et al. (2025). SeedLM: compressing LLM weights into seeds of pseudo-random generators. *ICLR 2025*. https://arxiv.org/abs/2410.10714v2
- <a id="ref-shazeer"></a>Shazeer, N. (2020). GLU variants improve transformer. arXiv:2002.05202. https://arxiv.org/abs/2002.05202 (full text read)
- <a id="ref-slim"></a>SLiM: one-shot quantized sparse plus low-rank approximation of LLMs (2024). arXiv:2410.09615. https://arxiv.org/html/2410.09615v4 (authors not recorded; numbers differ by version)
- <a id="ref-prosparse"></a>Song, C., Han, X., et al. (2025). ProSparse: introducing and enhancing intrinsic activation sparsity within large language models. arXiv:2402.13516. https://arxiv.org/abs/2402.13516
- <a id="ref-cyclical"></a>Srinivas, S., Kuzmin, A., Nagel, M., van Baalen, M., Skliar, A., Blankevoort, T. (2022). Cyclical pruning for sparse neural networks. *CVPR 2022 Workshops*. https://openaccess.thecvf.com/content/CVPR2022W/ECV/html/Srinivas_Cyclical_Pruning_for_Sparse_Neural_Networks_CVPRW_2022_paper.html
- <a id="ref-selfdata"></a>Thangarasa, V., et al. (2024). Self-data distillation for recovering quality in pruned large language models. *NeurIPS 2024 workshop*. https://arxiv.org/abs/2410.09982
- <a id="ref-vandeven"></a>van de Ven, G. M., Siegelmann, H. T., Tolias, A. S. (2020). Brain-inspired replay for continual learning with artificial neural networks. *Nature Communications* 11, 4069. https://ideas.repec.org/a/nat/natcom/v11y2020i1d10.1038_s41467-020-17866-2.html
- <a id="ref-freelunch"></a>Wagner, M., Roux, C., Zimmer, M., Pokutta, S. (2025). A free lunch in LLM compression: revisiting retraining after pruning. arXiv:2510.14444 (NeurIPS 2026 poster per the conference site). https://arxiv.org/abs/2510.14444v1
- <a id="ref-qsparse"></a>Wang, H., Ma, S., Wang, R., Wei, F. (2024). Q-Sparse: all large language models can be fully sparsely-activated. arXiv:2407.10969. https://arxiv.org/abs/2407.10969v3
- <a id="ref-you"></a>You, J., Leskovec, J., He, K., Xie, S. (2020). Graph structure of neural networks. *ICML 2020*. https://proceedings.mlr.press/v119/you20b.html
- <a id="ref-si"></a>Zenke, F., Poole, B., Ganguli, S. (2017). Continual learning through synaptic intelligence. *ICML 2017*. https://proceedings.mlr.press/v70/zenke17a.html
- <a id="ref-oats"></a>Zhang, S., Papyan, V. (2025). OATS: outlier-aware pruning through sparse and low rank decomposition. *ICLR 2025*. https://arxiv.org/html/2409.13652v3 (full text read in part)
- <a id="ref-moefication"></a>Zhang, Z., et al. (2022). MoEfication: transformer feed-forward layers are mixtures of experts. *Findings of ACL 2022*. https://aclanthology.org/2022.findings-acl.71
- <a id="ref-modularity"></a>Zhang, Z., et al. (2023). Emergent modularity in pre-trained transformers. *Findings of ACL 2023*. https://aclanthology.org/2023.findings-acl.250

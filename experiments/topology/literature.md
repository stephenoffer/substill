# Multi-layer topology pruning: what brains do, what ML has tried, and what to test

Literature review for the topology experiment. Written December 2026.

**How to read the citations.** Every reference in the list at the end has a URL that I opened or that came back in a search result. Most papers I read only as an abstract or a search summary. Where I opened the full text (arXiv HTML) and took numbers from its tables, the entry says "full text read". Anything marked *(unverified)* I could not confirm from a primary source.

**The baseline everything is compared against.** Substill scores each weight of a linear layer `y = Wx` locally, either by the output energy it writes, `W_ij² E[x_j²]` (Wanda-style), or by the OBS saliency `W_ij² / [A⁻¹]_jj` with `A = E[x xᵀ]` (SparseGPT-style). It prunes the same fraction of every row and refits the rest of the row by least squares. Layers are pruned in order, each one on the inputs produced by the already-pruned layers before it.

---

## Summary

- **Brains remove synapses by relative, correlational competition, not by raw activity.** An input that fails to co-vary with its neighbours or its target cell loses, while others stay active ([Balice-Gordon & Lichtman 1994](#ref-balice); [Buffelli et al. 2003](#ref-buffelli); [Winnubst et al. 2015](#ref-winnubst)). Silencing everything does not cause elimination, and sensory deprivation actually *slows* spine loss ([Zuo et al. 2005](#ref-zuo)). Unreliable synapses are the ones removed after depression ([Wiegert & Oertner 2013](#ref-wiegert)).
- **Each neuron's total input is held near a set point; Hebbian signals decide which inputs survive.** Homeostasis fixes the budget and correlation picks the winners ([Turrigiano et al. 1998](#ref-turrigiano); [Butz & van Ooyen 2013](#ref-butz); [Gallinaro et al. 2022](#ref-gallinaro)). That matches substill's per-row budget. Wanda's ablation agrees: in LLMs, comparing weights within each output row beats comparing them across the whole layer ([Sun et al. 2024](#ref-wanda)).
- **Brains grow tentatively and prune at a decreasing rate.** New contacts start silent or transient and are kept only if correlated activity stabilises them ([Vardalaki et al. 2022](#ref-vardalaki); [Holtmaat et al. 2005](#ref-holtmaat)). Pruning is fast early and slow later, and in simulation that schedule gives more efficient networks ([Navlakha et al. 2015](#ref-navlakha)). The ML versions are zero-initialised regrowth (RigL, DSnoT) and gradual, multi-shot pruning. Both have measured benefits.
- **The ML evidence that beats a SparseGPT-style local criterion comes from better objectives and solvers, not from new per-weight scores.** The objectives use the dense model as the target, or match a whole block's output. The solvers are multi-shot, ADMM or ALPS. Gradient- or Fisher-informed scores give small gains on LLMs at 50% sparsity (about 0.06 perplexity for GBLM-Pruner). The full Kronecker-factored curvature of LLM Surgeon wins clearly but costs about 56 hours on 4×H100, against under 5 minutes for SparseGPT on Llama-2-7B.
- **Mean compensation is well supported in structured pruning and nearly free.** FLAP and variance-based pruning delete near-constant inputs and fold their means into a bias. For unstructured OBS with a refit, I found no paper that runs the refit on the input covariance and adds a bias. It is cheap and cannot do worse on the layer's own output, so it belongs near the top of the list.
- **Replacing transformer blocks with linear maps works but costs more accuracy per parameter than weight pruning.** ReplaceMe keeps about 90–92% of benchmark quality at 25% of parameters removed, while unstructured pruning at that level is close to lossless. Cross-layer linearisation is a latency tool, not a way to beat weight pruning at equal sparsity.
- **Several brain-inspired ideas have no evidence of helping a trained transformer after the fact.** These are wiring-cost penalties, homeostatic rescaling on top of a least-squares refit, and activity-only "use it or lose it" scores beyond what `E[x²]` already captures.

---

## 1. Neuroscience

### 1.1 What a connection is

A chemical synapse is a presynaptic release site facing a postsynaptic density (PSD) full of glutamate receptors. In cortex the postsynaptic side usually sits on a dendritic spine. Strength tracks size. In CA1, AMPA receptor number follows spine head geometry: mushroom spines hold up to about 150 receptors and thin spines very few ([Matsuzaki et al. 2001](#ref-matsuzaki)). In neocortex, paired recordings followed by electron microscopy found a linear relation between PSD area and EPSP amplitude, with at least 2.7 release sites per synapse on average ([Holler et al. 2021](#ref-holler)). That paper's point is that synaptic weights can be read from EM reconstructions.

A connection between two neurons is often several synapses. In a reconstruction of 334 layer 2/3 pyramidal cells in mouse V1, synapse sizes fit a mixture of two log-normals. Where a pair of cells shares two synapses, the "binary" component (small vs. large state) is strongly correlated across the two synapses, while the analog size within a state is not ([Dorkenwald et al. 2022](#ref-dorkenwald2022)). One reading is that a connection has an on/off state plus a graded weight. In ML terms that is a mask plus a magnitude.

Silent synapses have NMDA receptors but no AMPA receptors. They transmit nothing at rest but can be switched on by correlated activity. They are common in development and were thought to be rare in adults ([Hanse et al. 2013](#ref-hanse)). Vardalaki et al. (2022) imaged 2,234 synapses on layer 5 neurons in adult mouse V1 and found about 25% lacking AMPA receptors. These sat at the tips of filopodia, and Hebbian pairing unsilenced them ([Vardalaki et al. 2022](#ref-vardalaki)). MIT press material said 30%; the paper says about 25%. So the adult cortex keeps a pool of zero-weight, ready-to-use contacts.

### 1.2 When synapses form and when they go

**Overproduction, then pruning.** Development builds more connections than the adult keeps and then removes them. This holds for synapses and for long-range axons; callosal projections are a classic case ([Innocenti & Price 2005](#ref-innocenti)). Early spontaneous activity, and later sensory experience, decides what stays ([Katz & Shatz 1996](#ref-katzshatz)).

**Rate of pruning.** In developing mouse cortex, the synapse elimination rate falls over time: a fast early phase and a long slow phase. In simulations, that decreasing rate produced more efficient and robust networks than constant or increasing rates ([Navlakha et al. 2015](#ref-navlakha)).

**Adolescence and early adulthood.** In human prefrontal cortex, spine density in childhood is two to three times the adult value. It falls from puberty and keeps falling through the third decade ([Petanjek et al. 2011](#ref-petanjek)). Variation in complement component 4 (C4) raises schizophrenia risk, and mice lacking C4 prune fewer synapses. That links over-pruning to a disease whose onset coincides with late pruning ([Sekar et al. 2016](#ref-sekar)).

**Turnover in adults.**
- In mouse neocortex, thin spines come and go over days while thick spines last months. The persistent fraction (lifetime of 8 days or more) rises from 35% at P16–25 to 73% at P175–225 ([Holtmaat et al. 2005](#ref-holtmaat)).
- Grutzendler et al. (2002) reported spines becoming "remarkably stable" in adults ([Grutzendler et al. 2002](#ref-grutzendler)). Trachtenberg et al. (2002) found barrel cortex more dynamic: a secondary summary gives about 60% of spines stable over 8 days at 6–10 weeks, with turnover increased by novel experience ([Trachtenberg et al. 2002](#ref-trachtenberg)). The disagreement is mostly about age and imaging interval.
- Learning makes new spines, and only a small fraction survive for weeks. The survivors are associated with retained skills ([Yang et al. 2009](#ref-yang2009)). Shrinking the spines potentiated by a motor task with an optogenetic probe erased that task and not another one ([Hayashi-Takagi et al. 2015](#ref-hayashi)).
- Hippocampus is much more volatile. CA1 spines turn over within weeks ([Attardo et al. 2015](#ref-attardo)). Super-resolution imaging measured about 40% turnover in 4 days, mostly among small spines (small sample, 3 mice) ([Pfeiffer et al. 2018](#ref-pfeiffer)).

**Homeostatic plasticity.** Blocking activity in cortical cultures scales up quantal amplitudes, and raising activity scales them down. This keeps firing near a set point while preserving relative strengths ([Turrigiano et al. 1998](#ref-turrigiano)).

**Synaptic tagging and capture.** A weak stimulus sets a local "tag" at a synapse. The change is consolidated only if plasticity-related proteins, made in response to strong activity elsewhere in the cell, arrive while the tag lasts ([Frey & Morris 1997](#ref-frey); [Redondo & Morris 2011](#ref-redondo)). It is a two-factor rule: local eligibility plus a cell-wide signal.

### 1.3 Who decides which synapse goes

**Relative, not absolute, activity.**
- At the neuromuscular junction, blocking receptors in a small patch of a junction eliminates the synapses there for the long term. Blocking the whole junction does not ([Balice-Gordon & Lichtman 1994](#ref-balice)). Active sites destabilise inactive neighbours.
- Genetically weakening transmission from one of two inputs to the same muscle fibre makes that input lose the competition ([Buffelli et al. 2003](#ref-buffelli)).
- Both results say elimination depends on activity *relative to competitors* on the same target.

**Synchrony with neighbours.**
- In developing mouse visual cortex in vivo, synapses whose activity was poorly synchronised with neighbours within about 12 µm lost transmission frequency. Artificially raising their local synchrony stabilised them ([Winnubst et al. 2015](#ref-winnubst)).
- The proposed mechanism is a push-pull between neurotrophins. BDNF stabilises in-sync synapses, and proBDNF acting through p75NTR weakens out-of-sync ones. The conversion depends on MMP9 and NMDA receptors ([Niculescu et al. 2018](#ref-niculescu)).
- A model built on those molecules produces timing-dependent cooperation and distance-dependent competition between synapses on a dendrite ([Kirchner & Gjorgjieva 2021](#ref-kirchner)).

**Spike timing.** At cultured hippocampal synapses, presynaptic spikes shortly before postsynaptic ones potentiate and the reverse order depresses, within tens of milliseconds ([Bi & Poo 1998](#ref-bipoo)). In models, STDP alone creates competition between a neuron's inputs. When the timing window is net depressive, inputs uncorrelated with the output weaken and inputs with causal timing win ([Song, Miller & Abbott 2000](#ref-song); the uncorrelated-input argument rests on a truncated snippet, *partly unverified*).

**Reliability.** After optogenetically induced LTD in hippocampal slice cultures, depressed synapses were often eliminated over the following days. Survival correlated with how *reliably* a synapse transmitted, not with spine size or calcium amplitude ([Wiegert & Oertner 2013](#ref-wiegert)).

**Tags and executioners.**
- Complement protein C1q is localised to synapses during postnatal pruning, and mice lacking C1q or C3 keep excess synapses ([Stevens et al. 2007](#ref-stevens)).
- Microglia engulf retinogeniculate inputs during peak pruning through the C3/CR3 pathway, and less active inputs are engulfed more ([Schafer et al. 2012](#ref-schafer)).
- The "don't eat me" signal CD47 is enriched at more active inputs. Without CD47 or its receptor, microglia over-prune and lose their preference for less active inputs ([Lehrman et al. 2018](#ref-lehrman)).
- Not all removal is phagocytic. Experience-dependent removal of retinogeniculate synapses in the sensory-driven phase uses microglial TWEAK acting on neuronal Fn14 ([Cheadle et al. 2020](#ref-cheadle)).
- In adult CA1, astrocytes rather than microglia do most activity-dependent removal of excitatory synapses, through MEGF10. Without it, excess and functionally impaired synapses accumulate ([Lee et al. 2021](#ref-lee2021)).

**Experience is needed to prune.** Trimming whiskers in adolescent mice *reduced* spine elimination in barrel cortex, and restoring whiskers accelerated it. The effect weakens with age but persists in adults ([Zuo et al. 2005](#ref-zuo)). Pruning is driven by patterned input, not by disuse alone.

**Much of synaptic change is noise.** In active cortical cultures, synapses sharing the same pre- and postsynaptic cells covaried only modestly in size. A conservative split attributed about 40% of size changes to specific activity history, about 10% to cell-wide processes and about 50% to spontaneous, synapse-autonomous fluctuation. Synapses keep remodelling even with activity blocked ([Dvorkin & Ziv 2016](#ref-dvorkin)). Reviews argue that this volatility is a real challenge to the idea that memories sit in fixed synapses ([Mongillo et al. 2017](#ref-mongillo)).

### 1.4 The specific question: are constant or noisy synapses removed?

I found no experiment that compares a tonic, unmodulated input with a modulated one of the same mean rate and measures elimination. The answer has to be assembled from indirect evidence:

- **Noisy and uncorrelated inputs lose.** STDP with a net-depressive window weakens inputs uncorrelated with the output. Out-of-sync synapses lose strength in vivo. Unreliable synapses are removed after depression. Under every rule above, a synapse whose activity "jumps around" without predicting the target cell's activity is a loser.
- **Constant inputs carry no correlational signal, so Hebbian rules give them no advantage.** Their mean drive is handled by homeostatic set points: scaling, intrinsic excitability, and structural homeostasis that adds or removes inputs to hold the firing rate. In ML terms the mean goes into the bias.
- **Raw activity level is not the criterion.** Whole-junction blockade spares synapses, and sensory deprivation slows pruning. Activity matters *relative to competitors on the same target*, plus a protective tag for the more active ones (CD47).
- **Individual decisions are noisy.** About half of synaptic size change is spontaneous ([Dvorkin & Ziv 2016](#ref-dvorkin)). The brain's rule is statistically right on average, not exact per synapse.

The closest ML quantity is a weight's effect on the loss, `E[(∂L/∂y_i · x_j)²] · W_ij²`, which is a Fisher or second-order saliency. Scholl et al. (2021) derived exactly this kind of rule for a biological network. A Fisher-information pruning criterion can be computed locally as a pre-post activity correlation. In their Boltzmann-machine simulations, pruning by weight alone did not produce efficient architectures ([Scholl et al. 2021](#ref-scholl)).

### 1.5 Computational models of structural plasticity

- **Homeostatic structural plasticity.** A neuron grows spines and boutons when its activity is below a set point and retracts them when above. Synapses form by random pairing of free elements. This simple rule reproduced cortical reorganisation after retinal lesions, including boutons overshooting and then being pruned ([Butz & van Ooyen 2013](#ref-butz)). Rate homeostasis plus rewiring in recurrent networks also forms associative memory engrams. Joint stimulation grows connections among co-active cells while each cell's total in- and out-degree stays roughly fixed ([Gallinaro et al. 2022](#ref-gallinaro)).
- **STDP plus structural plasticity.** Contacts appear at a low spontaneous rate and are removed when their strength falls near zero. Different presynaptic neurons compete, while the several contacts of one presynaptic neuron cooperate through postsynaptic firing. The model reproduced whisker-trimming rewiring in a barrel-cortex network ([Deger et al. 2018](#ref-deger)).
- **Synaptic sampling.** Weights and connectivity sample from a posterior instead of converging to a point estimate. Spine motility is the sampling noise, and networks recover from perturbations ([Kappel et al. 2015](#ref-kappel)). This directly inspired DeepR ([Bellec et al. 2018](#ref-deepr)). A related view says each synapse tracks the mean and the uncertainty of its weight ([Aitchison et al. 2021](#ref-aitchison)).
- **Decreasing-rate pruning.** See §1.2 ([Navlakha et al. 2015](#ref-navlakha)).
- **Information-theoretic local pruning.** A Fisher-information rule that a synapse can estimate from pre/post correlations ([Scholl et al. 2021](#ref-scholl)).
- **Energy.** Most of the brain's energy goes to synaptic transmission ([Harris et al. 2012](#ref-harris)). One audit puts cortical communication at 35 times the cost of computation and argues that both costs are needed to predict synapse number ([Levy & Calvert 2021](#ref-levy)). Removing unneeded synapses saves real energy, which is one reason brains prune.

### 1.6 Connectomes: what predicts whether a connection exists

- **Proximity is not enough.** In a saturated EM reconstruction of mouse neocortex, axons touching dendritic spines did not reliably form synapses, refuting the strong form of Peters' rule ([Kasthuri et al. 2015](#ref-kasthuri)).
- **Like connects to like.** In mouse V1, the few strong connections link neurons whose responses are most correlated ([Cossell et al. 2015](#ref-cossell)). Across the MICrONS volume (about 75,000 imaged neurons registered to EM with more than 200,000 cells), neurons with similar feature tuning connect preferentially within and across areas, including feedback. Feature similarity predicted synapses beyond what axon-dendrite proximity explained. In RNN models, ablating like-to-like connections hurt more than ablating random ones ([Ding et al. 2025](#ref-ding)).
- **Wiring plus fitted parameters predicts function in the fly.** The adult *Drosophila* connectome has about 139,000 neurons and 50 million synapses ([Dorkenwald et al. 2024](#ref-flywire)). A leaky integrate-and-fire model with weights taken straight from it predicted neurons involved in feeding and grooming, confirmed by optogenetics ([Shiu et al. 2024](#ref-shiu)). A visual-system model that fixed connectivity and fitted only single-neuron and synapse parameters with deep learning predicted activity across 26 studies. The authors note this works better when connectivity is sparse ([Lappalainen et al. 2024](#ref-lappalainen)).

For pruning, the lesson is that in biology which connections *exist* is itself information, and it is predicted by functional correlation.

### 1.7 Long-range connections that skip levels, and wiring economy

- **Hierarchy with skips.** The primate visual hierarchy has many processing streams, and about 10% of pathways do not fit a strict hierarchy ([Felleman & Van Essen 1991](#ref-felleman)). Laminar origin of projecting neurons (SLN) gives a graded hierarchical distance, and feedback connections are more numerous than feedforward ([Markov et al. 2014](#ref-markov2014)).
- **Many connections, mostly weak.** Inter-areal connection weights span five orders of magnitude (log-normal) and decay exponentially with distance. A one-parameter model built on that "exponential distance rule" reproduces the network's core, its efficiency and its wire-length minimisation ([Ercsey-Ravasz et al. 2013](#ref-ercsey)). A secondary summary reports that about 66% of possible area pairs are connected (*unverified*). Long-range skips mostly exist, but they carry little weight.
- **Bypass routes.** Koniocellular LGN neurons project directly to motion area MT, skipping V1. This may explain residual motion vision after V1 damage ([Sincich et al. 2004](#ref-sincich)). Layer 5 cortical neurons also drive higher-order thalamus (for example pulvinar), which relays to other cortical areas. These transthalamic routes run in parallel with direct cortico-cortical ones ([Miller-Hansen & Sherman 2022](#ref-sherman); this framework comes mainly from one group).
- **Economy.** Brain networks trade wiring cost against efficiency, and many useful topological features carry a wiring premium ([Bullmore & Sporns 2012](#ref-bullmore)). Cortical wiring sits close to minimum conduction delay and cable attenuation given the other constraints ([Chklovskii et al. 2002](#ref-chklovskii)). RNNs trained with a penalty proportional to connection length in 3D develop sparse, modular, small-world structure resembling cortex ([Achterberg et al. 2023](#ref-achterberg)).

**What transfers to transformers.** In a transformer the residual stream makes every "long-range" connection free in wiring: any layer can read what any earlier layer wrote. The brain's wiring-cost argument therefore has no direct counterpart. What does transfer is the pattern that long-range paths exist but are weak, plus the bypass idea of a cheap direct route alongside an expensive processed one. In ML, the bypass idea becomes linear replacement of blocks (§2.4).

### 1.8 Brain mechanisms and their ML counterparts

| Brain mechanism | ML counterpart | Evidence it helps compress trained nets |
|---|---|---|
| Use it or lose it (activity level) | `E[x²]`-weighted scores (Wanda, substill), APoZ | Yes, and substill already uses it |
| Hebbian or correlation stabilisation, STDP | Fisher or gradient-correlation saliency | Small gains on LLMs (§2.2) |
| Competition among inputs to one cell; homeostatic in-degree | Per-row sparsity budget | Supported: per-output beats per-layer in Wanda |
| Removal of unreliable synapses | Signal-to-noise or posterior-uncertainty pruning | Training-time only (variational methods) |
| Overproduce, prune at a decreasing rate | Gradual or multi-shot pruning | Yes (ADMM gradual, LLM Surgeon multi-shot) |
| Silent synapses and transient spines | Zero-initialised regrowth (RigL, DSnoT) | Yes, mainly at ≥60% sparsity |
| Synaptic scaling | Per-row rescaling after pruning | Subsumed by a least-squares refit |
| Tag-and-capture; complement tags plus CD47 protection | Two-stage scores; protected outlier channels | Indirect (OWL protects outlier layers) |
| Wiring-cost minimisation | Distance penalties (BIMT, seRNN) | Training-time only, none post hoc |
| Bypass routes (LGN to MT, pulvinar) | Linear skip replacing blocks | Works for latency; worse per parameter |

---

## 2. Machine-learning analogues

### 2.1 Dynamic sparse training: prune and regrow

- **SET** starts each layer as a random sparse graph. During training it repeatedly removes the smallest-magnitude weights and regrows the same number at random. The method is framed as network-science inspired, evolving toward a scale-free topology ([Mocanu et al. 2018](#ref-set)).
- **DeepR** comes from synaptic sampling. Gradient descent plus a random walk keeps the connection count fixed; a connection whose parameter crosses zero goes dormant and a random dormant one is revived. At a few percent connectivity it beat pruning from dense ([Bellec et al. 2018](#ref-deepr)).
- **RigL** prunes by magnitude and regrows the connections with the largest dense gradient, initialised to zero so the output is unchanged. On ImageNet ResNet-50 at 80% and 90% sparsity it reached 74.6% and 72.0% top-1, against SET's 72.9% and 69.6% and dense-to-sparse magnitude pruning's 75.6% and 73.9%. With five times the training it reached 76.6% and 75.7% ([Evci et al. 2020](#ref-rigl), full text read). The authors tried non-zero initialisation for regrown weights and it was no better. Gradient-guided growth beats the "random sprout" idea from SET.
- **GraNet** combines gradual magnitude pruning with zero-cost regrowth, which it calls "neuroregeneration". It reports better sparse-to-sparse ResNet-50 results than several dense-to-sparse methods at the same training time ([Liu et al. 2021](#ref-granet)).
- **NeST** grows connections and neurons by gradient (the "baby brain" stage) and then prunes by magnitude (the "adult brain" stage). It reports 15.7× and 30.2× fewer parameters for AlexNet and VGG-16 ([Dai et al. 2017](#ref-nest)).
- **LLMs, training-free.** DSnoT starts from a Wanda or SparseGPT mask and swaps weights in and out of each row to reduce the layer's reconstruction error, with no backpropagation. Its growth score favours weights whose input has a large mean relative to its variance, `W_rk E[A_r]/Var(A_r)`, matched to the sign of the mean error. Results on LLaMA-7B ([Zhang et al. 2024](#ref-dsnot), full text read):

| Method | 50% | 60% | 70% |
|---|---:|---:|---:|
| Wanda | 7.26 | 10.69 | 88.84 |
| Wanda + DSnoT | 7.12 | 10.22 | 62.05 |
| SparseGPT | | 10.41 | |
| SparseGPT + DSnoT | | 9.65 | |

  On LLaMA-2-7B at 60%, SparseGPT goes from 10.14 to 9.67. DSnoT takes seconds.
- **LLMs, pre-training.** Dynamic sparse training of LLMs shows loss spikes after topology updates. SMET attributes them to Adam giving newly regrown weights oversized updates and fixes it with optimizer warm-up and density-aware learning rates ([Xiao et al. 2026](#ref-smet), ICML 2026; the abstract gives no numbers). Scaling-law work finds that when a dense checkpoint exists, pruning it beats sparse training from scratch ([Frantar et al. 2024](#ref-sparsescaling)). That supports compressing trained models rather than training sparse.

### 2.2 Pruning criteria for a single layer

**Second-order and reconstruction methods.**
- Optimal Brain Damage uses a diagonal Hessian ([LeCun et al. 1990](#ref-obd)). Optimal Brain Surgeon uses the full inverse Hessian and adjusts the remaining weights, and it beat magnitude pruning and OBD ([Hassibi & Stork 1992](#ref-obs)).
- OBC made exact layer-wise OBS practical for post-training compression ([Frantar et al. 2022](#ref-obc)). SparseGPT made it scale to 175B models: 50–60% unstructured sparsity in one shot with small perplexity loss, where magnitude pruning collapses past 30% ([Frantar & Alistarh 2023](#ref-sparsegpt)).
- Better solvers for the same layer-wise problem give the largest published gains over SparseGPT. ADMM updates with gradual mask selection reach LLaMA-7B perplexity 9.22 against SparseGPT's 10.51 at 60%, and 18.66 against 26.30 at 70% ([Boža 2024](#ref-boza)). ALPS reports 29% lower perplexity at 70% on Llama-3-8B ([Meng et al. 2024](#ref-alps)).

**Activation-weighted scores.**
- Wanda scores `|W_ij|·‖x_j‖` per output row, with no weight update ([Sun et al. 2024](#ref-wanda)).
- Its ablation on LLaMA-7B at 50% (full text read) shows per-output grouping beating per-layer grouping for every metric: magnitude 13.41 vs 17.29, SparseGPT's metric 7.41 vs 7.91, Wanda 7.26 vs 7.95. These were run without a weight update.
- A SparseGPT-style update did not help Wanda at 50% (7.26 vs 7.32) but helped magnitude pruning a lot.
- RIA normalises each weight by its row and column totals and adds activation information ([Zhang et al. 2024](#ref-ria)).

**Gradient, Fisher and Taylor scores.**
- First-order Taylor importance estimates the loss change from removing a filter and correlated above 93% with a reliable importance estimate on ImageNet CNNs ([Molchanov et al. 2019](#ref-taylor)). Fisher pruning derives and extends it ([Theis et al. 2018](#ref-theis)). oBERT uses an empirical-Fisher OBS at BERT scale ([Kurtic et al. 2022](#ref-obert)).
- On LLMs, GBLM-Pruner adds normalised gradients to a Wanda-style score. At 50% the gains over Wanda are small: LLaMA-2-7B 6.86 vs 6.92, and LLaMA-30B 5.18 vs 5.24. In 2:4 sparsity SparseGPT stays ahead (10.82 vs 11.91) ([Das et al. 2023](#ref-gblm)).

**Movement and trajectory scores.** Movement pruning removes weights that shrink during fine-tuning, even large ones. It wins at high sparsity (under 15% of weights left) on BERT fine-tuning and loses to magnitude pruning at low sparsity ([Sanh et al. 2020](#ref-movement)). It needs a training trajectory.

**Noise and uncertainty scores.** Variational methods prune weights whose posterior has substantial mass at zero (low signal-to-noise). Graves (2011) did this with a diagonal Gaussian posterior ([Graves 2011](#ref-graves)). Sparse variational dropout learns per-weight dropout rates and removed up to 280× parameters on LeNet and 68× on VGG-like nets ([Molchanov et al. 2017](#ref-svd)). These need training. Under a Laplace approximation, a trained weight's posterior variance is about `1/(N F_ii)`, so its signal-to-noise squared is about `N W² F_ii`. That is OBD with a Fisher diagonal. The "noisy synapse" criterion and the Fisher saliency are the same quantity for a trained network.

**Variance and mean compensation.**
- FLAP scores each input channel by its variance over calibration tokens times the squared norm of its weight column. Its "weighted input feature variance" score is `Var(x_j)·‖W_:,j‖²`. After pruning it adds the bias `W(1−M)x̄` so the mean of what was removed is kept ([An et al. 2024](#ref-flap), full text read).
- On LLaMA-7B at 50% structured sparsity, the variance score beat the norm score (`E[x_j²]`-style) in three of four structure settings. The gaps are large under uniform allocation (57.57 vs 84.79 and 38.31 vs 128.75) and 31.80 vs 34.09 in FLAP's adaptive setting. The paper shows the bias-compensation ablation only as a figure.
- Variance-based pruning for ViTs removes the MLP neurons with the lowest post-activation variance and folds their means into the next layer's bias. Mean compensation alone kept 55.19% of accuracy before fine-tuning, the variance score alone 26.04%, and both together 66.40%. Post-activation variance worked far better than pre-activation variance ([Berisha et al. 2025](#ref-vbp)).
- I found no paper that applies mean compensation inside an unstructured OBS refit, meaning running the refit on the input covariance and adding a bias. A February 2026 preprint adds an "analytic energy compensation" after LLM pruning using first-order statistics ([Yu et al. 2026](#ref-statcorr)). Its exact formula was not in the abstract.

**Dead and constant features in LLMs.**
- In OPT models, which use ReLU, more than 70% of the neurons in some early layers of the 66B model never fire on a large dataset ([Voita et al. 2024](#ref-voita)). This is APoZ-style dead-unit detection ([Hu et al. 2016](#ref-apoz)), and `E[x²]=0` already catches it.
- In the other direction, a handful of "massive activations", about 100,000 times larger than the rest, sit in fixed feature dimensions on specific tokens (the start token, the first period or newline). They act as input-independent bias terms. Zeroing four of them in LLaMA2-7B collapses the model ([Sun et al. 2024b](#ref-massive)).
- Anything that uses calibration moments has to decide whether to include those token positions. They dominate both `E[xxᵀ]` and the covariance.

**Downstream importance.**
- NISP scores the neurons of the last hidden layer and propagates importance backwards through the weights. Earlier layers are judged by their effect on that layer's response, not their own output ([Yu et al. 2018](#ref-nisp)).
- LLM Surgeon approximates each layer's loss curvature as a Kronecker product `G ⊗ A`. Here `A` is the input covariance and `G` the covariance of output gradients from the language-model loss (empirical Fisher). It allocates sparsity with one global threshold, prunes in several shots, and makes correlated updates within each layer. It explicitly ignores cross-layer interactions ([van der Ouderaa et al. 2024](#ref-surgeon), full text read).
- Its unstructured results on Llama-2-7B (WikiText-2, SparseGPT rerun by the authors) are 6.08 vs 6.51 at 50%, 5.66 vs 5.94 at 60% of weights kept, and 5.36 vs 5.71 at 70% kept. The cost: about 56 hours on 4×H100, against under 5 minutes on one GPU for SparseGPT.

### 2.3 Beyond one layer: multi-layer objectives

- **Error propagation.** SparseGPT prunes each layer on the outputs of the already-pruned layers and matches that layer's own dense output on those inputs. Several methods instead use the dense model as the reference:
  - **GPTAQ** (quantization) matches each quantized layer's output to the *full-precision* model's output, which corrects error accumulated upstream. It is an OBC-style closed form in about 20 extra lines over GPTQ ([Li et al. 2025](#ref-gptaq)).
  - **Shin et al.** (pruning, EMNLP 2024) add block-wise reconstruction and "global propagation" (feeding each block the dense model's activations). On LLaMA-7B at 50%, mean perplexity over three datasets goes from 9.67 to 8.86 for SparseGPT, 9.28 to 8.83 for Wanda and 23.78 to 9.14 for magnitude ([Shin et al. 2024](#ref-shin), full text read).
  - Zero-shot accuracy did *not* improve for SparseGPT: 55.49 layer-wise, slightly better than any block variant. It improved for Wanda (54.24 to 56.22).
  - Adding cross-block reconstruction lowered calibration error but raised test error on LLaMA-7B (0.48 to 0.37 calibration, 2.30 to 2.53 test). Larger models overfit the calibration set more, and self-generated calibration data reduced the problem.
  - **CoPE** (AAAI 2027 per arXiv) shifts each projection's target by the residual inherited from earlier pruned layers, estimated from paired dense and pruned streams. It also couples the projections inside attention. It reports up to 46% lower perplexity on top of Wanda, SparseGPT and OBR ([Lu et al. 2026](#ref-cope); only the abstract was available).
- **Coupled layers in the MLP.** SparseLLM introduces auxiliary variables for the MLP's pre- and post-activation outputs. Up, gate and down projections are then solved jointly by alternating closed-form updates, while attention is pruned locally ([Bai et al. 2024](#ref-sparsellm), full text read). WikiText-2 perplexity:

| Model | 70%: SparseGPT / SparseLLM | 80% | 90% |
|---|---|---|---|
| LLaMA-2-7B | 15.98 / 16.15 | 53.20 / 49.96 | 344.97 / 225.23 |
| OPT-66B | 9.45 / 9.37 | 28.27 / 16.45 | 7803 / 7504 |

  At 70% it ties SparseGPT. The gains appear at 80% and above, where neither model is usable. It runs 2–15× slower per layer.
- **Block-wise objectives.** BESA learns per-layer sparsity inside each transformer block by minimising block reconstruction error with differentiable masks. It prunes 7B–70B models on one A100 in about 5 hours ([Xu et al. 2024](#ref-besa)). EBFT fine-tunes a pruned model block by block on 256 calibration samples, in about 30 minutes for LLaMA-7B ([Guo et al. 2024](#ref-ebft)).
- **Layer allocation.** OWL sets each layer's sparsity in proportion to its share of activation outliers. At 70% it beats Wanda by 61.22 and SparseGPT by 6.80 perplexity ([Yin et al. 2024](#ref-owl)). Gains at 50% are small (*not checked in the tables*).

### 2.4 Cross-layer redundancy and linear structure

**Evidence that blocks are nearly linear.**
- With the residual stream included, the map between consecutive decoder layers' embeddings is close to linear: generalised Procrustes similarity is about 0.99. Without the residual, linearity drops ([Razzhigaev et al. 2024](#ref-linear)).
- Deep layers can be removed with surprisingly little damage. Gromov et al. remove up to half the layers of some open models with small loss after QLoRA "healing" ([Gromov et al. 2025](#ref-gromov)).
- ShortGPT removes layers whose input and output are most similar ([Men et al. 2025](#ref-shortgpt)). A public comment on the paper notes those layers look redundant for MMLU but not for perplexity or other tasks.
- SLEB removes whole blocks by measured redundancy without fine-tuning ([Song et al. 2024](#ref-sleb)). LaCo merges rear layers into earlier ones by parameter differences ([Yang et al. 2024](#ref-laco)).

**Replacing blocks with cheaper maps.**
- LLM-Streamline replaces a run of consecutive low-importance layers with a small trained network. It keeps 93% of classification and 77% of generation performance at 25% pruning on 7B and 13B models ([Chen et al. 2025](#ref-streamline)).
- ReplaceMe fits one linear map by least squares (or a cosine loss) from block *i*'s MLP output to the residual change through block *i+n*, then folds it into block *i*'s down projection, so no parameters are added ([Shopkhoev et al. 2025](#ref-replaceme), full text read). On Llama-2-7B at 25% of parameters, training-free, it keeps 92.5% of average benchmark quality (cosine fit) or 89.9% (least squares). On Llama-3-8B-Instruct, perplexity rises from the dense value to about 16, against 2,217 for simply dropping the same layers. At 50% it keeps 38.6 average accuracy against 30.4 for Gromov et al.'s layer removal. Cosine distance between hidden states picked the right blocks; L2 distance did not.
- LinearPatch traces most layer-pruning damage to an activation-scale mismatch at the cut. A fused Hadamard transform plus channel scaling keeps 94.15% of Llama-3-8B's quality with 5 of 32 layers removed ([Chen et al. 2025b](#ref-linearpatch)).
- At NVIDIA, Puzzle builds heterogeneous models from a library of block variants, including "linear" and "no-op" replacements trained by block-wise distillation ([Puzzle, 2024](#ref-puzzle)). FFN Fusion then turns runs of consecutive FFNs, which have low inter-layer dependency, into one wider parallel FFN. It reports a 1.71× latency speedup on a 253B model derived from Llama-3.1-405B ([Bercovich et al. 2025](#ref-ffnfusion)).

**Depth versus width at equal parameters.** Minitron found width pruning better than depth pruning once retraining is allowed, while depth pruning gives more speed ([Muralidharan et al. 2024](#ref-minitron)). Substill's own survey found deleting whole layers costs every LLM tested more than deleting single weights (docs/junk.md). Attention layers tolerate removal better than MLPs: up to 33% of Mistral-7B's attention layers can go without MMLU loss ([Siddiqui et al. 2024](#ref-siddiqui)).

**Shared structure across layers.** Basis Sharing represents weight matrices from pairs of layers as combinations of one shared SVD basis with per-layer coefficients. It reports up to 25% lower perplexity than SVD-LLM at 20–50% compression ([Wang et al. 2025](#ref-basis)).

**Merging redundant neurons.**
- NoiseOut merges hidden neurons with highly correlated activations ([Babaeizadeh et al. 2016](#ref-noiseout)).
- Neuron merging adds a pruned neuron's outgoing weights, scaled, to its most cosine-similar kept neuron. Reviewers noted the benefit fades once fine-tuning is allowed ([Kim et al. 2020](#ref-merging)).
- Model folding clusters similar neurons with k-means, merges them data-free and repairs activation statistics. It was tested on ResNet-18 and LLaMA-7B ([Wang et al. 2025b](#ref-folding)).
- SliceGPT rotates the residual stream onto its principal components and deletes the weakest directions. It removes up to 25% of parameters at about 99% of zero-shot quality on Llama-2-70B and OPT-66B ([Ashkboos et al. 2024](#ref-slicegpt)).
- For unstructured pruning, the OBS refit already exploits linear redundancy *within* a layer. A weight on an input that the other inputs predict well has a large `[A⁻¹]_jj`, so it is cheap to delete and the refit covers for it.

**Interpretability work on cross-layer edges.**
- Skip transcoders, which add an affine skip term to a sparse MLP replacement, reconstruct MLP outputs better with no loss in interpretability. Part of each MLP's computation is linear in its input ([Paulo et al. 2025](#ref-transcoders)).
- Circuit discovery prunes *edges* between components in different layers, which is literally multi-layer topology pruning. ACDC kept 68 of 32,000 edges in GPT-2 small for one task ([Conmy et al. 2023](#ref-acdc)). Edge Pruning found circuits more than 99.96% sparse in CodeLlama-13B ([Bhaskar et al. 2024](#ref-edgeprune)).
- These circuits explain one behaviour, not general language modelling, so they say nothing about how sparse a whole model can be.
- Optimal ablation replaces a component with the constant that minimises expected loss, rather than zero or its mean, and gives smaller, lower-loss circuits ([Li & Janson 2024](#ref-oa)). That is the bias-compensation idea at component level.

**Adding cross-layer connections at training time.** DenseFormer lets each block read a learned weighted average of all earlier blocks' outputs. It improves perplexity for a few thousand extra parameters ([Pagliardini et al. 2024](#ref-denseformer)). This is evidence that extra skip paths are useful when trained in. It is not evidence for post-hoc compression.

### 2.5 Brain-inspired methods and how they fared

| Method | Inspiration | Tested on | Against strong baselines? |
|---|---|---|---|
| SET | Network science; random regrowth | MLPs, CNNs, RBMs | RigL's gradient regrowth beats it (72.9 vs 74.6 at 80%, ResNet-50) |
| DeepR | Synaptic sampling | Small nets, LSTMs | Beat pruning-from-dense only at a few percent density |
| GraNet | "Neuroregeneration" | ResNet-50 ImageNet | Competitive with dense-to-sparse at the same training time |
| NeST | Baby-brain growth, adult pruning | AlexNet, VGG, ResNet-50 | Pre-2019 baselines only |
| DPAP ([Han et al. 2024](#ref-dpap)) | Spine plasticity, activity traces | SNNs and ANNs | Not against LLM post-training methods |
| BIMT ([Liu et al. 2024](#ref-bimt)) | Wiring cost | Toy tasks, MNIST | Interpretability goal; accuracy 98.5% → 98.0% on MNIST |
| seRNN ([Achterberg et al. 2023](#ref-achterberg)) | Wiring cost in 3D | Small RNNs | Neuroscience modelling, not compression |
| Scholl et al. 2021 | Developmental pruning, Fisher | Boltzmann machines | Shows weight-only pruning is worse than Fisher |
| DSnoT | DST (prune and regrow) | LLaMA 7B–70B, post-training | Yes: helps at ≥60%, small at 50% |

None of the explicitly brain-inspired methods was evaluated on post-training LLM compression against SparseGPT or Wanda. Where an idea transferred, it did so through the ordinary ML formulation: gradient-guided regrowth, gradual schedules, Fisher saliency. The biological framing added nothing measurable on its own.

---

## 3. Testable criteria for a trained transformer

**Notation.**
- For a linear layer `y = Wx + b` with calibration inputs `x`: `A = E[xxᵀ]`, `μ = E[x]` and `C = A − μμᵀ`.
- `x̃` is the same layer's input when all earlier layers are already pruned, and `Ã = E[x̃x̃ᵀ]`.
- `g = ∂L/∂y` is backpropagated from the dense model's next-token loss, with `G = E[ggᵀ]` and `s_i = G_ii`.
- **B0** is the baseline: per-row budget, saliency `W_ij²/[Ã⁻¹]_jj` (or `W_ij² Ã_jj`), OBS refit with `Ã⁻¹`, and target `W x̃`.

**The ranking** orders criteria by how likely they are to beat B0 at equal sparsity on LLMs. Equal sparsity means equal non-zeros, with any added bias or bypass parameters counted.

| Rank | Criterion | Published? | Expected gain over B0 | Extra cost |
|---:|---|---|---|---|
| 1 | Dense-reference refit target | Yes (GPTAQ for quantization; Shin et al.; CoPE) | Moderate, rising with sparsity | 2× forward passes, one extra n×n moment |
| 2 | Centred OBS with bias (mean compensation) | Structured only (FLAP, VBP) | Small, never negative on the layer's own output | About zero |
| 3 | Multi-shot, decreasing-rate schedule; stronger layer solver | Yes (gradual ADMM, ALPS, LLM Surgeon) | Large at ≥60%, small at 50% | T× calibration passes |
| 4 | Prune-and-regrow swaps after OBS | Yes (DSnoT) | Small at 50%, moderate at 60–70% | Seconds to minutes |
| 5 | Joint gate/up/down (block) reconstruction | Yes (SparseLLM, BESA, EBFT) | Mainly ≥70%; overfitting risk | 2–15× per layer |
| 6 | Downstream sensitivity `s_i` for row and layer allocation | Diagonal: partly (GBLM, OWL-like). Full `G⊗A`: LLM Surgeon | Uncertain; may lose to per-row | One backward pass per sequence |
| 7 | Per-weight Fisher (signal-to-noise) score | Yes (OBD, Fisher pruning, GBLM) | Small | Same as 6 |
| 8 | Merging linearly redundant units within a layer | Yes (structured) | Negative at equal non-zeros | Low |
| 9 | Linear bypass of blocks across layers | Yes (ReplaceMe, LinearPatch) | Negative at equal non-zeros; good for latency | Low |
| 10 | Merging units across depth | Not found | Unknown, high risk | Moderate |
| 11 | Dead or constant unit detection | Yes (APoZ, dead neurons) | None beyond 2 | Zero |
| 12 | Weight trajectory stability | Movement pruning (fine-tuning only) | Unknown; checkpoints rarely available | High |
| 13 | Homeostatic per-row rescaling | Implicit in many | None on top of a refit | Zero |
| 14 | Wiring-cost penalty | Training-time only | None post hoc | n/a |

### 3.1 Dense-reference refit target (error-propagation correction)

**Definition.** For each row, solve `min E[(W_i x − W'_i x̃)²]` under the mask instead of `min E[(W_i x̃ − W'_i x̃)²]`. Completing the square shows this is the ordinary OBS problem on a corrected dense weight:

    W_c = W · E[x x̃ᵀ] · Ã⁻¹        (damped)
    then run B0 on W_c with Hessian Ã.

`W_c` undoes, where it can do so linearly, the error the earlier pruned layers put into `x̃`. The mask and refit then run unchanged on `W_c`. (This reduction is my algebra. GPTAQ derives an equivalent OBC-style update for quantization.) The centred version replaces the second moments with covariances and sets the bias to `E[W x] − W' E[x̃]`.

**Published.**
- GPTAQ for quantization ([Li et al. 2025](#ref-gptaq)).
- Global propagation, using dense inputs per block ([Shin et al. 2024](#ref-shin)).
- CoPE for pruning, with an inherited-residual target plus coupling inside attention ([Lu et al. 2026](#ref-cope)).

**For.**
- It is the cheapest way to make a local criterion multi-layer aware. The target carries all upstream damage, and nothing else in B0 changes.
- Shin et al. report SparseGPT's perplexity improving from 9.67 to 8.86 at 50% on LLaMA-7B, though combined with block-wise reconstruction.
- CoPE claims up to 46% lower perplexity.

**Against.**
- In Shin et al., zero-shot accuracy of SparseGPT did not improve.
- Fitting the dense output more tightly can overfit 128 calibration sequences. Check perplexity on held-out data (other C4 windows, WikiText) and not only the calibration loss.
- At 10–30% sparsity the upstream error is small, so expect little.

**Cost.** Keep a dense stream next to the pruned one: one extra forward pass per layer on the calibration set. Add one cross-moment `E[x x̃ᵀ]` (n×n, 0.8 GB in fp32 for n = 14,336) and one extra solve against `Ã`.

### 3.2 Centred OBS with bias (mean compensation)

**Definition.** Prune and refit against `C` instead of `A`, then set `b ← b + (W − W')μ`. The bias absorbs the mean of everything removed, so a weight on a near-constant input costs only its varying part. Because the bias adds a free direction, the optimum is never worse on the layer's own calibration output. This is what `prune_centered` in `criteria.py` implements.

**Published.**
- Structured: FLAP (variance score plus bias) ([An et al. 2024](#ref-flap)).
- Structured: variance-based pruning (variance score plus mean folded into the next bias) ([Berisha et al. 2025](#ref-vbp)).
- DSnoT's regrowth score uses `E[x]/Var(x)`.
- Unstructured OBS on the covariance: not found in my searches.

**For.**
- In FLAP's ablation, the variance score beats the uncentred norm score in three of four settings, by up to 90 perplexity points under uniform allocation.
- In variance-based pruning, mean compensation alone more than doubles the accuracy kept before fine-tuning.
- It matches the biology: the mean drive is handled homeostatically, and correlation decides survival.

**Against.**
- With a least-squares refit on `A`, B0 can already carry part of the mean through other inputs whose means are non-zero. The extra gain is likely much smaller than in the structured, no-refit settings where FLAP and variance-based pruning measured it.
- Llama-style layers have no bias. The added `d_out` parameters per layer are negligible but must be counted, and the model class changes.
- Massive activations on the first token dominate `C` and `A` alike. Report results both including and excluding position 0.

**Cost.** One mean vector per layer.

**Brain analogue.** Homeostatic set points absorb tonic drive, and Hebbian competition decides on the fluctuating part.

### 3.3 Multi-shot, decreasing-rate schedule (and a stronger layer solver)

**Definition.** Reach target sparsity `s` in `T` shots, for example `s_t = s·(1 − (1 − t/T)³)`. That is the cubic schedule of [Zhu & Gupta 2017](#ref-zhu): steep early, flat late, the shape [Navlakha et al. 2015](#ref-navlakha) found in mouse cortex. After each shot, recompute `Ã` (and the 3.1 target) on the partly pruned model and re-score. Optionally replace the single OBS pass per layer with ADMM or ALPS.

**Published.**
- Gradual mask selection plus ADMM updates ([Boža 2024](#ref-boza)).
- ALPS ([Meng et al. 2024](#ref-alps)).
- Multi-shot with curvature updates ([van der Ouderaa et al. 2024](#ref-surgeon)).

**For.**
- The largest verified gains over SparseGPT in the literature: 60% 9.22 vs 10.51, and 70% 18.66 vs 26.30 on LLaMA-7B ([Boža 2024](#ref-boza)).
- ALPS reports 29% lower perplexity at 70% on Llama-3-8B ([Meng et al. 2024](#ref-alps)).

**Against.**
- At 50% the gap is small.
- This is a better solver for the same local objective, not a topology criterion. Run it as a control so that criterion gains are not confused with solver gains.

**Cost.** T times the calibration and solve work, per layer or per model.

### 3.4 Prune-and-regrow swaps (rewiring)

**Definition.** After B0 picks a row's mask, repeatedly do the following:
1. Revive the pruned weight that most reduces that row's reconstruction error.
2. Remove the kept weight that costs least.
3. Keep the swap only if the row's error drops.

With an OBS refit, the swap test can be computed exactly from `Ã⁻¹`. DSnoT's cheaper version uses the sign of the mean error and `W_ij E[x_j]/Var(x_j)` for regrowth and the Wanda score for removal.

**Published.** DSnoT ([Zhang et al. 2024](#ref-dsnot)).

**For.**
- SparseGPT on LLaMA-7B at 60% improves from 10.41 to 9.65, and LLaMA-2-7B from 10.14 to 9.67.
- Wanda at 70% improves from 88.84 to 62.05.
- It takes seconds.
- It is the closest ML match to silent synapses and transient spines: try a connection at zero cost, keep it only if it helps.

**Against.** At 50%, Wanda improves only from 7.26 to 7.12, and SparseGPT + DSnoT at 50% was not reported.

**Cost.** Negligible next to calibration.

### 3.5 Joint MLP reconstruction (gate, up and down together)

**Definition.** Choose masks and weights for `W_gate`, `W_up` and `W_down` together to minimise `E‖MLP(x) − MLP'(x̃)‖²`. Options are alternating closed-form updates with an auxiliary variable for the hidden activation (SparseLLM) or gradient descent on block error with fixed or learned masks (EBFT, BESA). Attention can stay layer-wise.

**For.** Pruning `W_up` rows changes `W_down`'s inputs, and only a joint objective sees that. SparseLLM wins clearly at 80% and above, and block reconstruction plus dense inputs helped Wanda and magnitude a lot in Shin et al.

**Against.**
- At 70% SparseLLM ties SparseGPT (LLaMA-2-7B: 16.15 vs 15.98).
- Gains appear where perplexity is already unusable.
- Overfitting grows with model size.
- It costs 2–15× SparseGPT.

**Cost.** Moderate; a GPU-hour scale for 7B.

### 3.6 Downstream sensitivity for allocation across rows and layers

**Definition.** `s_i = E[(∂L/∂y_i)²]`, from one backward pass per calibration sequence through the dense model. If the gradient and the input are independent, the diagonal empirical Fisher of `W_ij` is `E[g_i² x_j²] ≈ s_i A_jj`, so the Fisher-OBD score is `s_i` times the local energy score. Inside one row, `s_i` is a constant: it changes neither the row's mask nor its refit. It matters only when rows, or layers, compete for a shared budget. The off-diagonal part of `G` couples rows, which is what LLM Surgeon's Kronecker-factored updates use.

**Published.**
- Full `G ⊗ A` with a global threshold: LLM Surgeon ([van der Ouderaa et al. 2024](#ref-surgeon)).
- Gradient-informed scores: GBLM-Pruner ([Das et al. 2023](#ref-gblm)).
- Layer allocation by outlier ratio: OWL ([Yin et al. 2024](#ref-owl)).

**For.** LLM Surgeon wins at every level on Llama-2-7B (50%: 6.08 vs 6.51) and on most OPT settings, mostly at 40–50% sparsity. At 10–30% on OPT-2.7B and OPT-6.7B, SparseGPT ties or wins narrowly. OWL's layer allocation helps at 70%.

**Against.**
- Wanda's ablation shows per-output competition beating per-layer competition for LLMs: SparseGPT's metric 7.41 vs 7.91 at 50% on LLaMA-7B.
- A diagonal `s_i` must overcome that handicap before it helps.
- The empirical Fisher from about 128 sequences is noisy.
- The brain's homeostatic in-degree is also a per-neuron budget.
- LLM Surgeon's win needs the full Kronecker factors and multi-shot updates at about 56 GPU-hours ×4.

**Expected outcome.** Row competition weighted by `s_i` is a coin flip against per-row B0. Layer-level allocation by `s`-weighted error is more promising at ≥60%. This is the `sensitive` arm of `run.py`; keep the `global` control (`s = 1`) to separate the allocation effect from the signal.

### 3.7 Per-weight Fisher score ("does this weight's activity correlate with anything useful?")

**Definition.** `F_ij = E[g_i² x_j²]`, without the independence approximation, and score `W_ij² F_ij`. This is the precise form of the idea that a weight whose contribution jumps around but is uncorrelated with what matters downstream is junk. Its contribution has high `E[x_j²]` but low `F_ij`. Under a Laplace posterior it is also the signal-to-noise criterion (§2.2). The first-order term `W_ij E[g_i x_j]` averages to about zero at a trained optimum, so the information is in the second moment.

**Published.** OBD, Fisher pruning ([Theis et al. 2018](#ref-theis)), and GBLM-Pruner for LLMs. Scholl et al. derive it as a local biological rule.

**For.** It is the most direct formalisation of the user's "noisy weight" idea and of STDP-style correlation.

**Against.**
- GBLM-Pruner gains about 0.06 perplexity over Wanda at 50% and loses to SparseGPT in 2:4.
- It ignores the refit that B0 does.
- Best used as a tie-breaker or a mixing term (`W² A_jj` blended with `W² F_ij`), not as a replacement.

**Cost.** One backward pass per sequence, plus per-layer accumulation of `g²` against `x²`: an outer product of squared vectors, `m×n` per layer.

### 3.8 Merging linearly redundant units within a layer

Neuron merging, model folding, NoiseOut and SliceGPT are structured. Substill's own survey found unit deletion costs LLMs more than weight deletion at equal parameter count. B0's refit already exploits within-layer linear redundancy among inputs. Expect a loss at equal non-zeros; use only if the goal is dense speedups.

### 3.9 Linear bypass across layers (the "skip-level" route)

**Definition.** For a run of blocks `i+1…i+n`, measure redundancy as the cosine distance between `h_i` and `h_{i+n}` (ReplaceMe found cosine, not L2, picks the right blocks). Fit `T` by least squares from block *i*'s MLP output to `h_{i+n}` minus block *i*'s post-attention residual. Fold `T` into `W_down` of block *i* and delete the run.

A partial variant keeps the run but prunes it hard and fits a low-rank bypass `UVᵀ` to the run's residual error. I found no published version of it. A rank-`r` bypass costs `2dr` parameters, about `2r/3` SwiGLU units' worth, so it pays only if it saves more than that in pruned weights.

**For.** ReplaceMe keeps about 90–92% at 25% training-free, and LinearPatch about 94% with 5 of 32 layers removed. Blocks are nearly linear with the residual ([Razzhigaev et al. 2024](#ref-linear)).

**Against.** At equal parameter count, unstructured weight pruning is far better: substill's table shows 95–101% of quality at 30% of weights. Perplexity after block linearisation rises several-fold.

**Cost.** Low.

### 3.10 Merging units across depth

**Definition.** For MLP unit `k` in layer `ℓ` and unit `m` in layer `ℓ' > ℓ`, the question is whether `a_m ≈ c·a_k` and whether their residual writes can be combined. If so, delete `m` and add `c·W'_down[:,m]` to `W_down[:,k]`.

**Status.** Not found published at unit level. Basis Sharing and LaCo share or merge *parameters* across layers, not units by activation.

**Risk.** Layers `ℓ+1…ℓ'−1` now see `m`'s write early, so it is exact only if they ignore that direction. Measure `R²` of `a_m` on `a_k` and the downstream KL change before investing.

### 3.11 to 3.14: low priority

- **Dead or constant units** (`E[x²] ≈ 0`, `Var(x) ≈ 0`). B0 already zeroes weights on inputs that never fire, and 3.2 handles constant ones. Voita et al. find many dead ReLU units in OPT; SwiGLU models rarely have exactly dead ones.
- **Trajectory stability.** Score weights by how much they moved, or how much they varied, across late training checkpoints. Only checkpointed families like Pythia or OLMo allow it. Movement pruning's evidence is from fine-tuning and favours it only at high sparsity. No post-hoc LLM evidence found.
- **Homeostatic rescaling** (restore each row's output variance after pruning). A per-row scale is one direction in the least-squares refit, so B0 already includes it. It could help only score-only methods.
- **Wiring-cost penalties.** These need training, and the residual stream makes distance meaningless. No evidence for post-hoc compression.

### 3.12 Protocol notes

- **Controls.** Run B0 per row, SparseGPT's original block-wide mask (rows competing inside 128-column blocks), and one stronger solver (3.3). Otherwise a criterion gain cannot be told apart from an allocation or solver gain.
- **Sparsities.** Report 30%, 50%, 60% and 70%. Every multi-layer method in the literature shows its gains growing with sparsity and small gains at 50%.
- **Overfitting.** Evaluate on held-out text and on zero-shot tasks, not only calibration loss. Shin et al. show reconstruction error and test perplexity diverging. Try self-generated calibration text if multi-layer objectives overfit.
- **Accounting.** Count any added bias or bypass parameters against the weights removed.
- **Massive activations.** Fix a policy for the first token and stick to it.

---

## 4. Things I could not verify or did not find

- I found no unstructured OBS method that refits on the input covariance with an added bias (3.2). I found no published unit-level linear bypass (3.9, partial variant) and no cross-depth unit merging (3.10). They may exist under names I did not search.
- No experiment directly compares tonic and modulated inputs of equal rate for synapse elimination (§1.4).
- **Puzzle:** I did not confirm the author list or how its "linear" blocks are fitted.
- **OWL:** I did not check gains at 50% sparsity in its tables.
- **Ercsey-Ravasz et al.:** the 66% inter-areal density figure came from a secondary summary.
- **Song, Miller & Abbott:** the uncorrelated-input argument came from a truncated snippet.
- **Trachtenberg et al.:** the stability figure (about 60% over 8 days) came from a secondary summary.
- **CoPE:** only the abstract was available (published 9–10 December 2026).
- **Statistical correction** ([Yu et al. 2026](#ref-statcorr)): only the abstract was available.
- **SMET:** only the abstract was available, with no numbers.
- **LLM Surgeon:** its SparseGPT baselines were rerun on WikiText-2 by the authors and differ from commonly quoted numbers (lower for Llama-2-7B, much higher for OPT-1.3B).
- **SparseLLM:** its Wanda baselines at 70% are unusually poor (for example 2,644 perplexity on LLaMA-2-7B).

---

## References

Surnames, titles, venues and years were checked against search results or the papers. Where a search result gave only surnames, first-name initials were filled in from memory, and these are the least reliable part of the list.

### Neuroscience

- <a id="ref-achterberg"></a>Achterberg, J., Akarca, D., Strouse, D. J., Duncan, J., Astle, D. E. (2023). Spatially embedded recurrent neural networks reveal widespread links between structural and functional neuroscience findings. *Nature Machine Intelligence* 5, 1369–1381. https://www.nature.com/articles/s42256-023-00748-9.pdf
- <a id="ref-aitchison"></a>Aitchison, L., Jegminat, J., Menendez, J. A., Pfister, J.-P., Pouget, A., Latham, P. E. (2021). Synaptic plasticity as Bayesian inference. *Nature Neuroscience* 24, 565–571. https://pmc.ncbi.nlm.nih.gov/articles/PMC7617048
- <a id="ref-attardo"></a>Attardo, A., Fitzgerald, J. E., Schnitzer, M. J. (2015). Impermanence of dendritic spines in live adult CA1 hippocampus. *Nature* 523, 592–596. https://pubmed.ncbi.nlm.nih.gov/26098371/
- <a id="ref-balice"></a>Balice-Gordon, R. J., Lichtman, J. W. (1994). Long-term synapse loss induced by focal blockade of postsynaptic receptors. *Nature* 372, 519–524. https://scilit.com/publications/d28fb4c7c182165e70a2d349a014828d
- <a id="ref-bipoo"></a>Bi, G., Poo, M. (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type. *J. Neuroscience* 18, 10464–10472. https://pmc.ncbi.nlm.nih.gov/articles/PMC6793365
- <a id="ref-buffelli"></a>Buffelli, M., et al. (last author Sanes, J. R.) (2003). Genetic evidence that relative synaptic efficacy biases the outcome of synaptic competition. *Nature* 424, 430–434. https://www.nature.com/articles/nature01844.pdf
- <a id="ref-bullmore"></a>Bullmore, E., Sporns, O. (2012). The economy of brain network organization. *Nature Reviews Neuroscience* 13, 336–349. https://www.doi.org/10.1038/NRN3214
- <a id="ref-butz"></a>Butz, M., van Ooyen, A. (2013). A simple rule for dendritic spine and axonal bouton formation can account for cortical reorganization after focal retinal lesions. *PLoS Computational Biology* 9, e1003259. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3794906/
- <a id="ref-cheadle"></a>Cheadle, L., et al. (2020). Sensory experience engages microglia to shape neural connectivity through a non-phagocytic mechanism. *Neuron* 108, 451–468. https://pmc.ncbi.nlm.nih.gov/articles/PMC7666095
- <a id="ref-chklovskii"></a>Chklovskii, D. B., Schikorski, T., Stevens, C. F. (2002). Wiring optimization in cortical circuits. *Neuron* 34, 341–347. https://repository.cshl.edu/id/eprint/28688/
- <a id="ref-cossell"></a>Cossell, L., Iacaruso, M. F., Muir, D. R., Houlton, R., Sader, E. N., Ko, H., Hofer, S. B., Mrsic-Flogel, T. D. (2015). Functional organization of excitatory synaptic strength in primary visual cortex. *Nature* 518, 399–403. https://pmc.ncbi.nlm.nih.gov/articles/PMC4843963
- <a id="ref-deger"></a>Deger, M., Seeholzer, A., Gerstner, W. (2018). Multicontact co-operativity in spike-timing-dependent structural plasticity stabilizes networks. *Cerebral Cortex* 28, 1396–1415. https://pmc.ncbi.nlm.nih.gov/articles/PMC6041941
- <a id="ref-ding"></a>Ding, Z., et al. (2025). Functional connectomics reveals general wiring rule in mouse visual cortex. *Nature* 640, 459–469. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11981947/
- <a id="ref-dorkenwald2022"></a>Dorkenwald, S., et al. (2022). Binary and analog variation of synapses between cortical pyramidal neurons. *eLife* 11, e76120. https://www.elifesciences.org/articles/76120v1
- <a id="ref-flywire"></a>Dorkenwald, S., et al. (FlyWire Consortium) (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124–138. https://pubmed.ncbi.nlm.nih.gov/39358518/
- <a id="ref-dvorkin"></a>Dvorkin, R., Ziv, N. E. (2016). Relative contributions of specific activity histories and spontaneous processes to size remodeling of glutamatergic synapses. *PLoS Biology* 14, e1002572. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5077109/
- <a id="ref-ercsey"></a>Ercsey-Ravasz, M., Markov, N. T., et al. (2013). A predictive network model of cerebral cortical connectivity based on a distance rule. *Neuron* 80, 184–197. https://doi.org/10.1016/j.neuron.2013.07.036 (see also https://provost.nd.edu/news/notre-dame-network-physicist-describes-network-model-of-brains-connectivity)
- <a id="ref-felleman"></a>Felleman, D. J., Van Essen, D. C. (1991). Distributed hierarchical processing in the primate cerebral cortex. *Cerebral Cortex* 1, 1–47. https://resolver.caltech.edu/CaltechAUTHORS:20120419-132810904
- <a id="ref-frey"></a>Frey, U., Morris, R. G. M. (1997). Synaptic tagging and long-term potentiation. *Nature* 385, 533–536. https://www.nature.com/articles/385533a0.pdf
- <a id="ref-gallinaro"></a>Gallinaro, J. V., Gašparović, N., Rotter, S. (2022). Homeostatic control of synaptic rewiring in recurrent networks induces the formation of stable memory engrams. *PLoS Computational Biology* 18, e1009836. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8865699/
- <a id="ref-grutzendler"></a>Grutzendler, J., Kasthuri, N., Gan, W.-B. (2002). Long-term dendritic spine stability in the adult cortex. *Nature* 420, 812–816. https://www.doi.org/10.1038/nature01276
- <a id="ref-hanse"></a>Hanse, E., Seth, H., Riebe, I. (2013). AMPA-silent synapses in brain development and pathology. *Nature Reviews Neuroscience* 14, 839–850. https://www.nature.com/articles/nrn3642.pdf
- <a id="ref-harris"></a>Harris, J. J., Jolivet, R., Attwell, D. (2012). Synaptic energy use and supply. *Neuron*. https://pmc.ncbi.nlm.nih.gov/articles/PMC3390818/ (PMC ID from a search result; that it is this paper is *unverified*)
- <a id="ref-hayashi"></a>Hayashi-Takagi, A., et al. (2015). Labelling and optical erasure of synaptic memory traces in the motor cortex. *Nature* 525, 333–338. https://www.nature.com/articles/nature15257
- <a id="ref-holler"></a>Holler, S., Köstinger, G., Martin, K. A. C., Schuhknecht, G. F. P., Stratford, K. J. (2021). Structure and function of a neocortical synapse. *Nature* 591, 111–116. https://www.nature.com/articles/s41586-020-03134-2.pdf
- <a id="ref-holtmaat"></a>Holtmaat, A. J. G. D., Trachtenberg, J. T., Wilbrecht, L., Shepherd, G. M., Zhang, X., Knott, G. W., Svoboda, K. (2005). Transient and persistent dendritic spines in the neocortex in vivo. *Neuron* 45, 279–291. https://repository.cshl.edu/id/eprint/22598/
- <a id="ref-innocenti"></a>Innocenti, G. M., Price, D. J. (2005). Exuberance in the development of cortical networks. *Nature Reviews Neuroscience* 6, 955–965. https://www.nature.com/articles/nrn1790
- <a id="ref-kappel"></a>Kappel, D., Habenschuss, S., Legenstein, R., Maass, W. (2015). Network plasticity as Bayesian inference. *PLoS Computational Biology* (November 2015). https://pmc.ncbi.nlm.nih.gov/articles/PMC4636322
- <a id="ref-kasthuri"></a>Kasthuri, N., et al. (2015). Saturated reconstruction of a volume of neocortex. *Cell* 162, 648–661. https://www.pubmed.gov/26232230/
- <a id="ref-katzshatz"></a>Katz, L. C., Shatz, C. J. (1996). Synaptic activity and the construction of cortical circuits. *Science* 274, 1133–1138. https://pubmed.ncbi.nlm.nih.gov/8895456/
- <a id="ref-kirchner"></a>Kirchner, J. H., Gjorgjieva, J. (2021). Emergence of local and global synaptic organization on cortical dendrites. *Nature Communications* 12, 4005. https://pmc.ncbi.nlm.nih.gov/articles/PMC8239006
- <a id="ref-lappalainen"></a>Lappalainen, J. K., et al. (2024). Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634, 1132–1140. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11525180/
- <a id="ref-lee2021"></a>Lee, J.-H., Kim, J.-Y., et al. (2021). Astrocytes phagocytose adult hippocampal synapses for circuit homeostasis. *Nature* 590, 612–617. https://www.nature.com/articles/s41586-020-03060-3.pdf
- <a id="ref-lehrman"></a>Lehrman, E. K., et al. (2018). CD47 protects synapses from excess microglia-mediated pruning during development. *Neuron* 100, 120–134. https://pmc.ncbi.nlm.nih.gov/articles/PMC6314207
- <a id="ref-levy"></a>Levy, W. B., Calvert, V. G. (2021). Communication consumes 35 times more energy than computation in the human cortex, but both costs are needed to predict synapse number. *PNAS*. https://pmc.ncbi.nlm.nih.gov/articles/PMC8106317 (preprint: https://www.biorxiv.org/content/10.1101/2020.04.23.057927v1.full)
- <a id="ref-markov2014"></a>Markov, N. T., et al. (2014). Anatomy of hierarchy: feedforward and feedback pathways in macaque visual cortex. *J. Comparative Neurology* 522, 225–259. https://pmc.ncbi.nlm.nih.gov/articles/PMC4255240
- <a id="ref-matsuzaki"></a>Matsuzaki, M., Ellis-Davies, G. C. R., Nemoto, T., Miyashita, Y., Iino, M., Kasai, H. (2001). Dendritic spine geometry is critical for AMPA receptor expression in hippocampal CA1 pyramidal neurons. *Nature Neuroscience* 4, 1086–1092. https://doi.org/10.1038/nn736
- <a id="ref-sherman"></a>Miller-Hansen, A. J., Sherman, S. M. (2022). *PNAS* paper on layer 5 driven transthalamic pathways in mouse somatosensory and visual cortex (exact title *unverified*). https://voices.uchicago.edu/shermanlab/files/2022/05/pnas.2201481119.pdf and https://pmc.ncbi.nlm.nih.gov/articles/PMC9173774
- <a id="ref-mongillo"></a>Mongillo, G., Rumpel, S., Loewenstein, Y. (2017). Intrinsic volatility of synaptic connections — a challenge to the synaptic trace theory of memory. *Current Opinion in Neurobiology* 46, 7–13. https://cris.huji.ac.il/en/publications/intrinsic-volatility-of-synaptic-connections-a-challenge-to-the-s/
- <a id="ref-navlakha"></a>Navlakha, S., Barth, A. L., Bar-Joseph, Z. (2015). Decreasing-rate pruning optimizes the construction of efficient and robust distributed networks. *PLoS Computational Biology* 11, e1004347. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4517947/
- <a id="ref-niculescu"></a>Niculescu, D., et al. (2018). A BDNF-mediated push-pull plasticity mechanism for synaptic clustering. *Cell Reports* 24, 2063–2074. https://www.pubmed.gov/30134168/
- <a id="ref-petanjek"></a>Petanjek, Z., et al. (2011). Extraordinary neoteny of synaptic spines in the human prefrontal cortex. *PNAS* 108, 13281–13286. https://pmc.ncbi.nlm.nih.gov/articles/PMC3156171
- <a id="ref-pfeiffer"></a>Pfeiffer, T., et al. (2018). Chronic 2P-STED imaging reveals high turnover of dendritic spines in the hippocampus in vivo. *eLife* 7, e34700. https://elifesciences.org/articles/34700
- <a id="ref-redondo"></a>Redondo, R. L., Morris, R. G. M. (2011). Making memories last: the synaptic tagging and capture hypothesis. *Nature Reviews Neuroscience* 12, 17–30. https://www.nature.com/articles/nrn2963
- <a id="ref-schafer"></a>Schafer, D. P., et al. (2012). Microglia sculpt postnatal neural circuits in an activity and complement-dependent manner. *Neuron* 74, 691–705. https://pubmed.ncbi.nlm.nih.gov/22632727/
- <a id="ref-scholl"></a>Scholl, C., Rule, M. E., Hennig, M. H. (2021). The information theory of developmental pruning: optimizing global network architectures using local synaptic rules. *PLoS Computational Biology* 17, e1009458. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8584672/
- <a id="ref-sekar"></a>Sekar, A., et al. (2016). Schizophrenia risk from complex variation of complement component 4. *Nature* 530, 177–183. https://pmc.ncbi.nlm.nih.gov/articles/PMC4752392
- <a id="ref-shiu"></a>Shiu, P. K., et al. (2024). A Drosophila computational brain model reveals sensorimotor processing. *Nature* 634, 210–219. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11446845/
- <a id="ref-sincich"></a>Sincich, L. C., Park, K. F., Wohlgemuth, M. J., Horton, J. C. (2004). Bypassing V1: a direct geniculate input to area MT. *Nature Neuroscience* 7, 1123–1128. https://hortonlab.ucsf.edu/node/131
- <a id="ref-song"></a>Song, S., Miller, K. D., Abbott, L. F. (2000). Competitive Hebbian learning through spike-timing-dependent synaptic plasticity. *Nature Neuroscience* 3, 919–926. https://www.dam.brown.edu/people/elie/NEUR_1680_2012/Song_Miller_Abbott_2000.pdf
- <a id="ref-stevens"></a>Stevens, B., et al. (2007). The classical complement cascade mediates CNS synapse elimination. *Cell* 131, 1164–1178. https://pubmed.ncbi.nlm.nih.gov/18083105/
- <a id="ref-trachtenberg"></a>Trachtenberg, J. T., Chen, B. E., Knott, G. W., et al. (last author Svoboda, K.) (2002). Long-term in vivo imaging of experience-dependent synaptic plasticity in adult cortex. *Nature* 420, 788–794. https://brianchenlab.mcgill.ca/wp-content/uploads/pdfs/trachtenberg-2002.pdf
- <a id="ref-turrigiano"></a>Turrigiano, G. G., Leslie, K. R., Desai, N. S., Rutherford, L. C., Nelson, S. B. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature* 391, 892–896. https://www.doi.org/10.1038/36103
- <a id="ref-vardalaki"></a>Vardalaki, D., Chung, K., Harnett, M. T. (2022). Filopodia are a structural substrate for silent synapses in adult neocortex. *Nature* 612, 323–327. https://www.nature.com/articles/s41586-022-05483-6.pdf
- <a id="ref-wiegert"></a>Wiegert, J. S., Oertner, T. G. (2013). Long-term depression triggers the selective elimination of weakly integrated synapses. *PNAS* 110, E4510–E4519. https://pmc.ncbi.nlm.nih.gov/articles/PMC3839749
- <a id="ref-winnubst"></a>Winnubst, J., Cheyne, J. E., Niculescu, D., Lohmann, C. (2015). Spontaneous activity drives local synaptic plasticity in vivo. *Neuron* 87, 399–410. https://herseninstituut.nl/publicaties/spontaneous-activity-drives-local-synaptic-plasticity-in-vivo/
- <a id="ref-yang2009"></a>Yang, G., Pan, F., Gan, W.-B. (2009). Stably maintained dendritic spines are associated with lifelong memories. *Nature* 462, 920–924. https://www.nature.com/articles/nature08577
- <a id="ref-zuo"></a>Zuo, Y., Yang, G., Kwon, E., Gan, W.-B. (2005). Long-term sensory deprivation prevents dendritic spine loss in primary somatosensory cortex. *Nature* 436, 261–265. https://www.nature.com/articles/nature03715

### Machine learning

- <a id="ref-flap"></a>An, Y., Zhao, X., Yu, T., Tang, M., Wang, J. (2024). Fluctuation-based adaptive structured pruning for large language models. *AAAI 2024*. arXiv:2312.11983. https://arxiv.org/html/2312.11983v1 (full text read; author list beyond the first two *unverified*)
- <a id="ref-slicegpt"></a>Ashkboos, S., Croci, M., Gennari do Nascimento, M., Hoefler, T., Hensman, J. (2024). SliceGPT: compress large language models by deleting rows and columns. *ICLR 2024*. https://arxiv.org/abs/2401.15024v2
- <a id="ref-noiseout"></a>Babaeizadeh, M., Smaragdis, P., Campbell, R. H. (2016). NoiseOut: a simple way to prune neural networks. arXiv:1611.06211. https://arxiv.org/pdf/1611.06211
- <a id="ref-sparsellm"></a>Bai, G., Li, Y., Ling, C., Kim, K., Zhao, L. (2024). SparseLLM: towards global pruning of pre-trained language models. *NeurIPS 2024*. https://arxiv.org/html/2402.17946v4 (full text read)
- <a id="ref-deepr"></a>Bellec, G., Kappel, D., Maass, W., Legenstein, R. (2018). Deep Rewiring: training very sparse deep networks. *ICLR 2018*. https://arxiv.org/abs/1711.05136v4
- <a id="ref-ffnfusion"></a>Bercovich, A., et al. (2025). FFN Fusion: rethinking sequential computation in large language models. *NeurIPS 2025*. https://arxiv.org/abs/2503.18908v1
- <a id="ref-vbp"></a>Berisha, U., Mehnert, J., Condurache, A. P. (2025). Variance-based pruning for accelerating and compressing trained networks. *ICCV 2025*. https://arxiv.org/html/2507.12988v1
- <a id="ref-edgeprune"></a>Bhaskar, A., Wettig, A., Friedman, D., Chen, D. (2024). Finding transformer circuits with edge pruning. *NeurIPS 2024*. https://arxiv.org/abs/2406.16778v2
- <a id="ref-boza"></a>Boža, V. (2024). Fast and effective weight update for pruned large language models. *TMLR 2024*. https://arxiv.org/abs/2401.02938v2
- <a id="ref-streamline"></a>Chen, X., Hu, Y., Zhang, J., et al. (2025). Streamlining redundant layers to compress large language models. *ICLR 2025*. https://arxiv.org/abs/2403.19135v4
- <a id="ref-linearpatch"></a>Chen, X., Bai, H., et al. (2025b). A simple linear patch revives layer-pruned large language models. *NeurIPS 2025*. https://arxiv.org/abs/2505.24680v2
- <a id="ref-acdc"></a>Conmy, A., Mavor-Parker, A. N., Lynch, A., Heimersheim, S., Garriga-Alonso, A. (2023). Towards automated circuit discovery for mechanistic interpretability. *NeurIPS 2023*. https://arxiv.org/abs/2304.14997 (author list beyond the first *unverified*)
- <a id="ref-nest"></a>Dai, X., Yin, H., Jha, N. K. (2017). NeST: a neural network synthesis tool based on a grow-and-prune paradigm. arXiv:1711.02017. https://arxiv.org/abs/1711.02017
- <a id="ref-gblm"></a>Das, R. J., Sun, M., Ma, L., Shen, Z. (2023). Beyond size: how gradients shape pruning decisions in large language models (GBLM-Pruner). arXiv:2311.04902. https://arxiv.org/abs/2311.04902v1
- <a id="ref-rigl"></a>Evci, U., Gale, T., Menick, J., Castro, P. S., Elsen, E. (2020). Rigging the lottery: making all tickets winners. *ICML 2020*. https://proceedings.mlr.press/v119/evci20a.html (full text read at https://ar5iv.labs.arxiv.org/html/1911.11134)
- <a id="ref-sparsegpt"></a>Frantar, E., Alistarh, D. (2023). SparseGPT: massive language models can be accurately pruned in one-shot. *ICML 2023*. https://proceedings.mlr.press/v202/frantar23a.html
- <a id="ref-sparsescaling"></a>Frantar, E., Riquelme, C., Houlsby, N., Alistarh, D., Evci, U. (2024). Scaling laws for sparsely-connected foundation models. *ICLR 2024*. https://arxiv.org/abs/2309.08520
- <a id="ref-obc"></a>Frantar, E., Singh, S. P., Alistarh, D. (2022). Optimal Brain Compression: a framework for accurate post-training quantization and pruning. *NeurIPS 2022*. https://arxiv.org/abs/2208.11580
- <a id="ref-graves"></a>Graves, A. (2011). Practical variational inference for neural networks. *NIPS 2011*. https://proceedings.neurips.cc/paper/2011/hash/7eb3c8be3d411e8ebfab08eba5f49632-Abstract.html
- <a id="ref-gromov"></a>Gromov, A., Tirumala, K., Shapourian, H., Glorioso, P., Roberts, D. A. (2025). The unreasonable ineffectiveness of the deeper layers. *ICLR 2025*. https://arxiv.org/abs/2403.17887
- <a id="ref-ebft"></a>Guo, S., et al. (2024). EBFT: effective and block-wise fine-tuning for sparse LLMs. arXiv:2402.12419. https://web3.arxiv.org/abs/2402.12419 (first author *unverified*)
- <a id="ref-dpap"></a>Han, B., Zhao, F., Zeng, Y., Shen, G. (2024). Developmental plasticity-inspired adaptive pruning for deep spiking and artificial neural networks. *IEEE TPAMI* (per library record; *unverified*). https://arxiv.org/abs/2211.12714v3
- <a id="ref-obs"></a>Hassibi, B., Stork, D. G. (1992). Second order derivatives for network pruning: Optimal Brain Surgeon. *NIPS 5*. https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html
- <a id="ref-apoz"></a>Hu, H., Peng, R., Tai, Y.-W., Tang, C.-K. (2016). Network trimming: a data-driven neuron pruning approach towards efficient deep architectures. arXiv:1607.03250. https://arxiv.org/abs/1607.03250
- <a id="ref-merging"></a>Kim, W., Kim, S., Park, M., Jeon, G. (2020). Neuron merging: compensating for pruned neurons. *NeurIPS 2020*. https://arxiv.org/abs/2010.13160
- <a id="ref-obert"></a>Kurtic, E., et al. (2022). The Optimal BERT Surgeon: scalable and accurate second-order pruning for large language models. *EMNLP 2022*. https://aclanthology.org/2022.emnlp-main.279
- <a id="ref-obd"></a>LeCun, Y., Denker, J. S., Solla, S. A. (1990). Optimal brain damage. *NIPS 2*. No URL opened; cited through Hassibi & Stork's comparison (*unverified directly*).
- <a id="ref-oa"></a>Li, M., Janson, L. (2024). Optimal ablation for interpretability. *NeurIPS 2024*. https://www.arxiv.org/abs/2409.09951
- <a id="ref-gptaq"></a>Li, Y., et al. (2025). GPTAQ: efficient finetuning-free quantization for asymmetric calibration. *ICML 2025*. https://proceedings.mlr.press/v267/li25dn.html
- <a id="ref-granet"></a>Liu, S., et al. (2021). Sparse training via boosting pruning plasticity with neuroregeneration. *NeurIPS 2021*. https://arxiv.org/abs/2106.10404
- <a id="ref-bimt"></a>Liu, Z., Gan, E., Tegmark, M. (2024). Seeing is believing: brain-inspired modular training for mechanistic interpretability. *Entropy* 26. https://arxiv.org/abs/2305.08746
- <a id="ref-cope"></a>Lu, H., Zhang, C., Zou, H., Wang, L., Lasaulce, S., Zhang, L., Guo, K., Debbah, M. A. (2026). CoPE: correcting propagated and coupled compression errors for post-training LLM pruning. arXiv:2612.14972 (AAAI 2027 per arXiv comments). https://arxiv.org/abs/2612.14972 (abstract only)
- <a id="ref-alps"></a>Meng, X., Behdin, K., Wang, H., Mazumder, R. (2024). ALPS: improved optimization for highly sparse one-shot pruning for large language models. *NeurIPS 2024*. https://arxiv.org/abs/2406.07831
- <a id="ref-shortgpt"></a>Men, X., et al. (2025). ShortGPT: layers in large language models are more redundant than you expect. *Findings of ACL 2025*. https://aclanthology.org/2025.findings-acl.1035
- <a id="ref-set"></a>Mocanu, D. C., et al. (2018). Scalable training of artificial neural networks with adaptive sparse connectivity inspired by network science. *Nature Communications* 9, 2383. https://arxiv.org/abs/1707.04780
- <a id="ref-svd"></a>Molchanov, D., Ashukha, A., Vetrov, D. (2017). Variational dropout sparsifies deep neural networks. *ICML 2017*. https://proceedings.mlr.press/v70/molchanov17a.html
- <a id="ref-taylor"></a>Molchanov, P., Mallya, A., Tyree, S., Frosio, I., Kautz, J. (2019). Importance estimation for neural network pruning. *CVPR 2019*. https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html (author list beyond the first *unverified*)
- <a id="ref-minitron"></a>Muralidharan, S., et al. (2024). Compact language models via pruning and knowledge distillation. *NeurIPS 2024*. https://arxiv.org/abs/2407.14679
- <a id="ref-denseformer"></a>Pagliardini, M., Mohtashami, A., Fleuret, F., Jaggi, M. (2024). DenseFormer: enhancing information flow in transformers via depth weighted averaging. *NeurIPS 2024*. https://arxiv.org/abs/2402.02622
- <a id="ref-transcoders"></a>Paulo, G., Shabalin, S., Belrose, N. (2025). Transcoders beat sparse autoencoders for interpretability. arXiv:2501.18823. https://arxiv.org/abs/2501.18823
- <a id="ref-puzzle"></a>NVIDIA (2024). Puzzle: distillation-based NAS for inference-optimized LLMs. arXiv:2411.19146. https://arxiv.org/abs/2411.19146 (author list *unverified*)
- <a id="ref-linear"></a>Razzhigaev, A., et al. (2024). Your transformer is secretly linear. *ACL 2024*. https://aclanthology.org/2024.acl-long.293
- <a id="ref-movement"></a>Sanh, V., Wolf, T., Rush, A. M. (2020). Movement pruning: adaptive sparsity by fine-tuning. *NeurIPS 2020*. https://papers.nips.cc/paper/2020/hash/eae15aabaa768ae4a5993a8a4f4fa6e4-Abstract.html
- <a id="ref-shin"></a>Shin, Park, Lee & Lee (2024). Rethinking pruning large language models: benefits and pitfalls of reconstruction error minimization. *EMNLP 2024*. https://aclanthology.org/2024.emnlp-main.68 (full text read at https://arxiv.org/html/2406.15524v2)
- <a id="ref-replaceme"></a>Shopkhoev, D., et al. (2025). ReplaceMe: network simplification via depth pruning and transformer block linearization. *NeurIPS 2025*. https://arxiv.org/html/2505.02819v4 (full text read)
- <a id="ref-siddiqui"></a>Siddiqui, S. A., et al. (2024). A deeper look at depth pruning of LLMs. arXiv:2407.16286. https://arxiv.org/abs/2407.16286v1
- <a id="ref-sleb"></a>Song, J., Oh, K., Kim, T., Kim, H., Kim, Y., Kim, J.-J. (2024). SLEB: streamlining LLMs through redundancy verification and elimination of transformer blocks. *ICML 2024*. https://proceedings.mlr.press/v235/song24f.html
- <a id="ref-wanda"></a>Sun, M., Liu, Z., Bair, A., Kolter, J. Z. (2024). A simple and effective pruning approach for large language models (Wanda). *ICLR 2024*. https://arxiv.org/abs/2306.11695 (full text read)
- <a id="ref-massive"></a>Sun, M., Chen, X., Kolter, J. Z., Liu, Z. (2024b). Massive activations in large language models. *COLM 2024*. https://arxiv.org/abs/2402.17762
- <a id="ref-theis"></a>Theis, L., Korshunova, I., Tejani, A., Huszár, F. (2018). Faster gaze prediction with dense networks and Fisher pruning. arXiv:1801.05787. https://arxiv.org/abs/1801.05787v1
- <a id="ref-surgeon"></a>van der Ouderaa, T. F. A., Nagel, M., van Baalen, M., Blankevoort, T. (2024). The LLM Surgeon. *ICLR 2024*. https://arxiv.org/html/2312.17244v1 (full text read)
- <a id="ref-voita"></a>Voita, E., Ferrando, J., Nalmpantis, C. (2024). Neurons in large language models: dead, n-gram, positional. *Findings of ACL 2024*. https://aclanthology.org/2024.findings-acl.75
- <a id="ref-basis"></a>Wang, J., Chen, Y.-G., Lin, I.-C., Li, B., Zhang, G. L. (2025). Basis Sharing: cross-layer parameter sharing for large language model compression. *ICLR 2025*. https://arxiv.org/abs/2410.03765
- <a id="ref-folding"></a>Wang, D., Šikić, H., Thiele, L., Saukh, O. (2025b). Forget the data and fine-tuning! Just fold the network to compress. *ICLR 2025*. https://arxiv.org/abs/2502.10216v1
- <a id="ref-smet"></a>Xiao, Q., Wu, B., Okanovic, P., Sternal, T., van Keulen, M., Mocanu, E., Pechenizkiy, M., Mocanu, D. C., Hoefler, T. (2026). Memory-efficient LLM training with dynamic sparsity: from stability to practical scaling. *ICML 2026*. https://arxiv.org/abs/2606.00888 (abstract only)
- <a id="ref-besa"></a>Xu, P., et al. (2024). BESA: pruning large language models with blockwise parameter-efficient sparsity allocation. *ICLR 2024*. https://arxiv.org/abs/2402.16880
- <a id="ref-laco"></a>Yang, Y., Cao, Z., Zhao, H. (2024). LaCo: large language model pruning via layer collapse. arXiv:2402.11187. https://arxiv.org/abs/2402.11187
- <a id="ref-owl"></a>Yin, L., et al. (2024). Outlier Weighed Layerwise sparsity (OWL): a missing secret sauce for pruning LLMs to high sparsity. *ICML 2024*. https://proceedings.mlr.press/v235/yin24e.html
- <a id="ref-nisp"></a>Yu, R., et al. (2018). NISP: pruning networks using neuron importance score propagation. *CVPR 2018*. https://arxiv.org/abs/1711.05908v1
- <a id="ref-statcorr"></a>Yu, P., Wang, J., Sui, X., Ling, N., Wang, W., Jiang, W. (2026). Efficient post-training pruning of large language models with statistical correction. arXiv:2602.07375. https://arxiv.org/abs/2602.07375 (abstract only)
- <a id="ref-ria"></a>Zhang, Y., et al. (2024). Plug-and-Play: an efficient post-training pruning method for large language models (RIA). *ICLR 2024*. https://proceedings.iclr.cc/paper_files/paper/2024/hash/db6ccc979860d7a233ecaf588bb23512-Abstract-Conference.html
- <a id="ref-dsnot"></a>Zhang, Y., Zhao, L., et al. (2024). Dynamic Sparse No Training: training-free fine-tuning for sparse LLMs. *ICLR 2024*. https://arxiv.org/abs/2310.08915 (full text read at https://arxiv.org/html/2310.08915v1)
- <a id="ref-zhu"></a>Zhu, M., Gupta, S. (2017). To prune, or not to prune: exploring the efficacy of pruning for model compression. arXiv:1710.01878. https://arxiv.org/abs/1710.01878

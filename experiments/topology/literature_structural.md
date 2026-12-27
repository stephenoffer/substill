# Structural plasticity: how brains remove connections and neurons, and training-time rules for shrinking a transformer by 70–90%

Second literature review for the topology experiment. Written December 2026.

It extends `literature.md` and does not repeat it. That review already covers what a synapse is, relative-activity competition at the neuromuscular junction (Balice-Gordon & Lichtman, Buffelli et al.), the BDNF/proBDNF push–pull between neighbouring synapses on a dendrite (Winnubst, Niculescu, Kirchner & Gjorgjieva), the basics of complement and CD47 tagging (Stevens, Schafer, Lehrman), adult spine turnover (Holtmaat, Grutzendler, Yang), Navlakha's decreasing-rate pruning, Turrigiano's synaptic scaling, synaptic sampling (Kappel, DeepR), Scholl's Fisher-information pruning, RigL, SET, GraNet, NeST, DSnoT and the one-shot LLM pruning criteria. Where this file depends on them it points to the section of `literature.md`.

**Why a second review.** Phase 1 (see `README.md`) found that one-shot criteria barely beat substill's per-row OBS prune with a least-squares refit, and that weighting by downstream sensitivity lowers perplexity but not benchmark scores. The goal now is to remove 70–90% of weights, or whole neurons. In ML that usually requires pruning during training. This review asks which mechanisms of synapse and neuron elimination are precise enough to become training-time rules, and what ML has measured for the closest rules.

**How to read the citations.** Every reference has a URL that I opened or that came back in a search result. "Full text read" means I extracted the text of the PDF or HTML and took numbers from its tables. Otherwise the numbers come from an abstract or a search summary. *(unverified)* marks a claim I could not check against a primary source. Several PubMed Central pages refused automated access, so for those papers I relied on abstracts and on the publisher's page.

**The baseline every proposal is compared against (B0).** Substill prunes each decoder linear layer once, to the target sparsity, with an equal budget per output row and the OBS refit. Then the student is distilled from the dense teacher with forward KL while the mask stays fixed (`scripts/junk/recover.py`: AdamW with betas (0.9, 0.95), no weight decay, 2% warm-up, cosine decay, peak learning rate 1e-5). The Llama-3.2-1B run in `docs/junk.md` used 6,000 steps × 4 × 1,024 C4 tokens, about 25M tokens. At 33% removed it kept 96% of benchmark quality. In Phase 1, one-shot pruning to 70% kept only 30–34% before any training.

---

## Summary

- **In every well-studied system, elimination is a contest among the inputs to one target, and the winner is strengthened before the losers are removed.** Climbing fibres start as more than five inputs of similar strength on each Purkinje cell. One is selectively strengthened from P3 to P7, it then moves onto the dendrite, and the others are removed in two phases ending around P17 ([Kano & Watanabe 2019](#ref-kano2019)). Ablating the winner reverses the loser's fate ([Carrillo et al. 2013](#ref-carrillo); at the neuromuscular junction, [Turney & Lichtman 2012](#ref-turney)). In ML terms the decision is visible as a growing gap in a score well before removal, and it stays reversible until late.
- **Only inputs that carry different signals compete.** At the neuromuscular junction, two nerves firing asynchronously with spikes at least 25 ms apart drive elimination, even with equal spike counts. Spikes within 20 ms count as synchronous and both inputs survive ([Favero et al. 2012](#ref-favero)). In a least-squares view, correlated inputs are interchangeable: substill's OBS refit already drops one and moves its weight onto the other, which is the ML form of this rule.
- **The executioner needs two keys: a "remove" tag that follows sustained weakening, and the absence of a "keep" signal that follows activity.** Silencing a retinal input activates caspase-3 next to its terminals, and without caspase-3 microglia stop removing inactive synapses ([Yu et al. 2025](#ref-yu2025)). Phosphatidylserine exposure is a local eat-me tag linked to C1q ([Scott-Hewitt et al. 2020](#ref-scotthewitt)). A neuron-derived decoy (neuronal SIRPα) sets when the pruning window opens and how much is removed ([Jiang et al. 2022](#ref-jiang2022)). This maps onto pruning with hysteresis, a protected set, and a global pruning season.
- **Survival is proportional to size, and size follows multiplicative noise.** Spine volumes are lognormal and change in proportion to their size ([Loewenstein et al. 2011](#ref-loewenstein)). A large part of that change happens without activity ([Hazan & Ziv 2020](#ref-hazan)). Kasai's fitted model, `dV = (0.2V + 0.01) dB` with elimination below 0.02 µm³, predicts a survival probability of about V/0.15 ([Kasai 2023](#ref-kasai2023)). An unbiased noisy learning process with an absorbing floor therefore behaves like magnitude pruning without computing any importance score.
- **Total synaptic weight per dendrite is conserved while synapses are removed.** After LTP, CA1 dendrites grow new spines, then lose small synapses, then enlarge the survivors, and the summed synaptic area per length of dendrite stays constant ([Bourne & Harris 2011](#ref-bourne)). Homeostatic scaling after deprivation is confined to the branches that just lost spines, and more loss gives more scaling ([Barnes et al. 2017](#ref-barnes)). This is a per-row budget with a refit concentrated where weights were lost, which is what substill already does once.
- **Development prunes fast and then slowly, and the topology then freezes.** Macaque V1 loses about 40% of its synapses between ages 2.7 and 5 years, roughly 5,000 synapses per second ([Bourgeois & Rakic 1993](#ref-bourgeois)). In mouse barrel cortex, 40% is lost in the first ten days after the peak and 11% in the next ten ([Navlakha et al. 2015](#ref-navlakha), full text read). Critical periods end when perineuronal nets form, and dissolving the nets reopens plasticity in adults ([Pizzorusso et al. 2002](#ref-pizzorusso)).
- **Whole neurons die when they lose their trophic support, but only inside a developmental window.** About 40% of cortical interneurons die between P7 and P11 ([Southwell et al. 2012](#ref-southwell)), and interneurons with low activity before that window are the ones more likely to die ([Wong et al. 2018](#ref-wong2018)). Removing the cochlea kills more than half of cochlear nucleus neurons in the first postnatal week, and the susceptibility ends abruptly between P7 and P9 ([Tierney et al. 1997](#ref-tierney)). After the window, deprived neurons shrink instead of dying.
- **Theory favours sparsifying while learning, after overgrowth.** With metabolic limits on synapse number, memory is maximised by overgrowth followed by deletion of the smallest synapses ([Chechik et al. 1998](#ref-chechik1998)). A perceptron storing patterns optimally with excitatory weights has more than half its synapses at zero ([Brunel et al. 2004](#ref-brunel)). A depression-biased learning rule (equivalent to an L1 penalty) reaches sparse connectivity with almost no loss of stored information, while pruning after learning to the same sparsity loses more and gives almost no gain in bits per synapse ([Sacramento et al. 2015](#ref-sacramento), full text read).
- **ML agrees on schedules and disagrees on iteration.** Gradual magnitude pruning holds language-model quality to about 80–90% sparsity when the starting model is 5–10 times larger than needed ([Zhu & Gupta 2017](#ref-zhu), full text read). A large first pruning step followed by gradual pruning beats starting from zero at 97% on BERT ([Kurtic et al. 2024](#ref-kurtic2024), full text read). For LLMs, two-stage schedules won at high compression (Sparse Llama 50% then 70%, [Agarwalla et al. 2024](#ref-agarwalla); Minitron 15B→8B→4B, +12% MMLU over one shot, [Muralidharan et al. 2024](#ref-minitron)). But within one compression step, Minitron found that one-shot pruning plus distillation beat iterative pruning at equal tokens (full text read).
- **Prune-and-regrow is fragile at LLM scale.** In LLaMA pre-training, plain RigL and SET lose to a static sparse mask (perplexity 25.75 and 24.71 against 22.90 at 50% density). The cause is that Adam gives newly regrown weights oversized updates. Resetting their optimizer state and warming up their learning rate turns that into a win (21.61) ([Xiao et al. 2026, SMET](#ref-smet), full text read).
- **The most plausible way to beat B0 at 80–90% is a developmental schedule:** one-shot to an intermediate sparsity, then pruning at a decreasing rate during distillation with substill's OBS prune and refit re-run on the student's current activations, then a frozen mask. The second is a wake/sleep cycle that lets a few connections regrow during training and prunes back with the OBS refit offline. Plain RigL-style regrowth, L1-style competitive shrinkage and learned masks rank lower at the 25M-token budget. A layer-wise feature-matching loss (SquareHead) has the strongest evidence of any single change at high sparsity, but it changes the loss rather than the topology, so it should be tested on B0 first.

---

## 1. Neuroscience: how and why connections and neurons are removed

### 1.1 One target, several inputs: who wins and when

**Neuromuscular junction (NMJ).** Each neonatal muscle fibre is contacted by several motor axons and ends with one. `literature.md` §1.3 covers the relative-efficacy results. Four newer findings sharpen the rule.

- **Synchrony switches competition off.** Chronic synchronous stimulation of the two nerves to a rat soleus kept muscle fibres multiply innervated for at least a month ([Busetto et al. 2000](#ref-busetto)). In adult re-innervation, asynchronous firing with spikes separated by at least 25 ms caused elimination even though both nerves delivered the same number of spikes. Spikes within 20 ms behaved as synchronous and elimination was prevented ([Favero et al. 2012](#ref-favero)). Motoneurons of one pool fire synchronously at birth and switch to uncorrelated firing just before elimination starts. The soleus switches later and eliminates later ([Buffelli et al. 2002](#ref-buffelli2002)).
- **Elimination is a tug of war, not a monotonic decline.** Time-lapse imaging of two fluorescently labelled axons at one junction showed that one axon's loss of territory coincides with the other's gain, and that an axon can lose territory and later regain it ([Walsh & Lichtman 2003](#ref-walsh)).
- **The loser is not defective.** When the stronger input was removed by laser, the soon-to-be-eliminated axon rapidly grew back into the vacated sites ([Turney & Lichtman 2012](#ref-turney)).
- **The presynaptic neuron has a budget too.** In mice where some motor neurons lack the transmitter-synthesising enzyme, the outcome at each junction depended on the identity of the competitor. A motor neuron's rank in the competitive hierarchy was inversely related to the size of its axonal arbor ([Kasthuri & Lichtman 2003](#ref-kasthuri2003)). A neuron that spreads its output over many targets competes weakly at each.

**Cerebellar climbing fibres (CF).** The clearest staged sequence ([Kano & Watanabe 2019](#ref-kano2019), review):

| Phase (mouse) | What happens | What it needs |
|---|---|---|
| Birth | More than five CFs of similar strength on each Purkinje cell soma | |
| P3 to about P7 | One CF is selectively strengthened ("functional differentiation") | P/Q-type Ca²⁺ channels in the Purkinje cell |
| From P9 | Only the strengthened CF translocates onto the dendrite and expands there | |
| About P7 to P11 | Early elimination of somatic CF synapses | P/Q channels |
| About P12 to P17 | Late elimination of the remaining somatic CFs | mGluR1→PKCγ, Arc, Sema7A, BDNF→TrkB in CFs |
| About P15 to P30 | Parallel-fibre synapses removed from proximal dendrites; about 100,000 remain on the distal dendrites by P30 | |

- Raising Purkinje-cell activity optogenetically for two days sped up elimination. Knocking down P/Q channels or Arc in the Purkinje cell blocked the speed-up. Arc was necessary only for the late phase and was not sufficient on its own ([Mikuni et al. 2013](#ref-mikuni)).
- Retrograde signals push both ways. Sema7A promotes late elimination, while Sema3A and progranulin protect CF synapses; knocking down Sema3A accelerated elimination from P8 to P18 ([Uesaka et al. 2014](#ref-uesaka), abstract; [Kano & Watanabe 2019](#ref-kano2019)).
- The CF that starts translocating becomes the winner. Photo-ablating it reversed the fate of its losing competitor, and most Purkinje cells were singly innervated by P21 ([Carrillo et al. 2013](#ref-carrillo)).

**Retinogeniculate synapses.** Relay neurons in the mouse dLGN receive about a dozen retinal inputs before eye opening and one to three in maturity, with the reduction between about P8 and P16 ([Chen & Regehr 2000](#ref-chenregehr), numbers from citing papers, *partly unverified*). The survivors strengthen. Dark rearing during the late, experience-dependent phase roughly doubled the number of inputs and halved their strength ([Kano & Watanabe 2019](#ref-kano2019)).

**The decision rule these systems share.**
1. Competition is among the inputs to one target. Relative efficacy decides it (`literature.md` §1.3), and only when the inputs are decorrelated.
2. The winner is strengthened first and the losers are removed later. The gap in strength is visible days before any synapse goes.
3. The outcome stays reversible until late: freeing territory rescues a loser.
4. Each presynaptic neuron's output is also limited, so neurons with large arbors are weak competitors everywhere.
5. The target's total drive is kept: the CF winner spreads over the dendrite and the NMJ winner takes the vacated territory.

**ML translation.** Rule 1 is substill's per-row budget. The synchrony result says what the OBS refit already does: two correlated inputs are interchangeable, so one can be dropped and its weight moved onto the other at no cost (a large `[A⁻¹]_jj`, `literature.md` §2.4). Rule 2 says to prune on the trend of a score, or to require a low score to persist, rather than on a snapshot. Rule 3 says pruned weights should stay eligible for regrowth until the mask is frozen. Rule 4 suggests a per-input-column budget as well as a per-row one; RIA's row-and-column normalisation is the closest one-shot criterion (`literature.md` §2.2). Rule 5 is the refit.

### 1.2 Neurotrophins: a limited reward and an active punishment

- **Limited supply.** The neurotrophic hypothesis holds that neurons with peripheral targets compete for limited target-derived factors, NGF being the first identified. Citing papers summarise developmental death as up to about 50% in several ganglia and CNS regions, or 20–80% of neurons with long projections around the time their axons reach the target ([Oppenheim 1991](#ref-oppenheim), review; numbers from citing papers, *unverified in the review itself*).
- **Active punishment of neighbours.** In sympathetic neurons, NGF signalling through TrkA makes a neuron secrete more BDNF and NT4. These act through p75 to kill neighbouring neurons. Strong TrkA signalling protects a neuron from this punishment, and p75 expression depends on innervation. In the authors' computational model, survival rests on a sensitisation started by NGF and amplified by positive feedback loops, and competition only worked when both the strength and the duration of signalling changed after NGF exposure. Removing the punishment signals delayed death in vivo, as the model predicted ([Deppmann et al. 2008](#ref-deppmann)).
- **Winning axons kill losing axons directly.** Winning sympathetic axons secrete BDNF in an activity-dependent way. It binds p75 on less active competing axons and triggers their degeneration, and pruning of sympathetic axons projecting to the eye requires both ([Singh et al. 2008](#ref-singh)).
- **Reward and punishment from one precursor.** In Xenopus co-cultures with two motoneurons on one muscle cell, proBDNF acting through p75 drives retraction of the less active terminal, while mature BDNF acting through TrkB stabilises the active one. Activity-dependent cleavage of proBDNF into mature BDNF decides which signal each terminal receives ([Je et al. 2012](#ref-je); exogenous proBDNF alone depresses transmission and causes retraction through presynaptic p75, [Yang et al. 2009](#ref-yang2009jcb)).
- **What decides single versus multiple innervation.** In van Ooyen and Willshaw's model, inputs compete for a neurotrophin released by the target, and each input's uptake depends on its receptor level, which the neurotrophin itself up-regulates. The form of that up-regulation decides whether the target ends singly or multiply innervated ([van Ooyen & Willshaw 1999](#ref-vanooyen); the single-versus-multiple statement is from the authors' precursor abstract).

**As an update rule.** For the inputs `i` to one target with a fixed supply `N`:

    uptake_i  = N · f(r_i a_i) / Σ_k f(r_k a_k)          (shared, limited supply)
    dr_i/dt   = uptake_i − δ r_i − λ r_i Σ_{k≠i} a_k     (consumption, plus punishment by active neighbours)
    remove i when r_i falls below a floor

`r_i` is the input's strength (receptor level), `a_i` its activity, and `f` the receptor up-regulation. A linear `f` lets several inputs coexist; a superlinear `f` produces winner-take-all. The punishment term makes an input's decay grow with the activity of its row-mates. In ML terms this is a per-row normalised update plus a weight decay whose strength rises with what the other weights in the row earn, plus an absorbing floor. The nearest ML relatives are soft-thresholding with a per-row multiplier, movement pruning's learned scores and the Lagrangian control in Sheared LLaMA (§3.5). It becomes Algorithm 5 in §4.

### 1.3 Tags, keys and executioners (beyond C1q, C3 and CD47)

- **Weakening sets a local death signal.** Silencing retinogeniculate inputs activated caspase-3 next to the silenced terminals. Mice lacking caspase-3 had defects in elimination driven by both spontaneous and visual activity, and their microglia engulfed fewer inactive synapses ([Yu et al. 2025](#ref-yu2025)). Proteomics of C1q-tagged synaptosomes found apoptosis-like processes inside the tagged synapses, and sensory deprivation that depressed synapses raised C1q ([Györffy et al. 2018](#ref-gyorffy)).
- **A membrane eat-me tag.** Phosphatidylserine is exposed locally at synapses during developmental pruning windows, and microglia engulf the labelled material. Without C1q, presynaptic phosphatidylserine exposure rose and its engulfment fell ([Scott-Hewitt et al. 2020](#ref-scotthewitt)).
- **The neuron sets the season.** Neuronal SIRPα sits presynaptically and acts as a decoy that keeps microglial SIRPα away from neuronal CD47. Deleting neuronal, but not microglial, SIRPα reduced phagocytosis, increased synapse number and impaired circuit function. Prolonging neuronal SIRPα expression extended the window in which microglia were highly phagocytic ([Jiang et al. 2022](#ref-jiang2022)). Deleting microglial SIRPα in neurodegeneration models increased synaptic engulfment and cognitive impairment ([Ding et al. 2021](#ref-ding2021)).
- **Elimination continues in adults.** In healthy adult mouse hippocampus, microglia engulf synaptic material. Depleting microglia or blocking phagocytosis prevented forgetting and kept engram cells together. Inhibiting complement only in engram cells blocked it, and the process depended on neuronal activity ([Wang et al. 2020](#ref-wang2020)).
- **Not all removal is whole.** Correlative light and electron microscopy showed microglia nibbling presynaptic boutons (trogocytosis) rather than engulfing whole synapses, independent of complement, and inducing spine-head filopodia ([Weinhard et al. 2018](#ref-weinhard)).

**What protects a synapse.** Being more active than its competitors (CD47 enrichment, `literature.md` §1.3), transmitting reliably (Wiegert & Oertner, `literature.md` §1.3), and not having been depressed recently (caspase-3, C1q). **ML translation:** a two-key rule. A weight is *tagged* when its contribution stays in the bottom of its row for several consecutive measurements, and *protected* while a usefulness signal tied to the training loss (for example a running average of `(∂L/∂W_ij · W_ij)²`) is high. Only tagged, unprotected weights are removed, and only inside a global pruning window. The tag decays if the weight recovers. This adds hysteresis to magnitude pruning, which neither GMP nor RigL has.

### 1.4 Spine size dynamics and survival

- **Intrinsic fluctuations dominate day to day.** Spines keep changing volume after synaptic activity is blocked. A model built on these fluctuations reproduces the rates of spine formation and elimination, the stationary distribution of volumes and the long persistence of large spines ([Yasumatsu et al. 2008](#ref-yasumatsu)). In Kasai's 2023 review the fitted model is `dV = (0.2V + 0.01) dB`, with `B` a Brownian motion, a starting volume of 0.03 µm³ and elimination when volume falls below 0.02 µm³; these values predict a persistence probability of about `V/0.15` ([Kasai 2023](#ref-kasai2023), figure caption).
- **Multiplicative dynamics give the lognormal.** Hundreds of spines imaged chronically in mouse auditory cortex had lognormally distributed sizes, and their changes were on average proportional to their size. A two-timescale multiplicative model converges to the lognormal ([Loewenstein et al. 2011](#ref-loewenstein)); a later summary gives the timescales as about 3 and 200 days (*unverified*). Size changes are well described as a Kesten process, a sum of multiplicative and additive noise ([Statman et al. 2014](#ref-statman)). Networks silenced from plating reached the same size diversity as active ones; silencing reduced the size of fluctuations but did not remove them ([Hazan & Ziv 2020](#ref-hazan)). Lognormal or heavy-tailed weights are the norm across the brain ([Buzsáki & Mizuseki 2014](#ref-buzsaki)).
- **Small spines learn, large spines persist.** Glutamate uncaging produced long-lasting enlargement in 55% of small spines and 5% of large ones; the authors suggested that large spines are physical memory traces ([Matsuzaki et al. 2004](#ref-matsuzaki2004)).
- **Additive versus multiplicative plasticity.** With spike-timing plasticity in which potentiation weakens for strong synapses and depression scales with the weight, the weight distribution is stable, unimodal and skewed, and there is little competition ([van Rossum et al. 2000](#ref-vanrossum)). Purely additive rules, by contrast, push weights to the bounds and are competitive (`literature.md` §1.3 on Song et al. 2000). So zeros come from the additive part; a purely multiplicative process never reaches zero.
- **Learning adds spines fast and removes old ones slowly.** Motor training raised spine formation in motor cortex rapidly (within an hour per one source). Elimination rose only after two or more days of training, after which spine density returned to its baseline. New spines formed during learning were preferentially stabilised and pre-existing spines were selectively eliminated ([Xu et al. 2009](#ref-xu2009)).
- **A conserved budget per dendritic segment.** After theta-burst LTP in adult CA1, serial-section EM showed spinogenesis, then loss of small excitatory and inhibitory synapses, then enlargement of the survivors by two hours. The summed synaptic area per length of dendrite stayed constant ([Bourne & Harris 2011](#ref-bourne)).
- **Compensation is local and immediate.** In amygdala intercalated neurons, potentiating or depressing some inputs changed other inputs in the opposite direction, so total synaptic weight changed little ([Royer & Paré 2003](#ref-royer)). In awake mouse V1, spines potentiated during receptive-field plasticity had depressed neighbours, through Arc-dependent AMPA receptor redistribution ([El-Boustani et al. 2018](#ref-elboustani)). After visual deprivation, homeostatic spine enlargement was confined to dendritic branches that had just lost spines, and branches with more loss enlarged more ([Barnes et al. 2017](#ref-barnes)).
- **Adult turnover is slow.** Over 18 months in adult mouse barrel cortex, about 26% of spines were eliminated and 19% formed ([Zuo et al. 2005](#ref-zuo2005); numbers from an aggregator page, *unverified*).

**ML translation.**
- Under driftless multiplicative noise with an absorbing floor, the chance that a weight survives is proportional to its size. Magnitude pruning is what an unbiased, noisy learner with a floor does anyway; a learner that adds noise (DeepR, synaptic sampling) prunes stochastically along the same ranking.
- Zeros need an additive, L1-like component (Sacramento, §2). Multiplicative updates alone give no zeros.
- Learning produces a swap at constant density: add new connections fast, then remove old weak ones (Xu 2009). That is prune-and-regrow at a fixed budget.
- The Bourne & Harris and Barnes results are a per-row budget plus a refit concentrated in the rows that lost weights. Substill's OBS refit does exactly that, once. Running it again after each pruning event during training is the direct analogue.

### 1.5 Developmental time course and the end of the critical period

| Measurement | Numbers | Source |
|---|---|---|
| Macaque V1 synaptic density | Rises to about 90 per 100 µm³ by month 3, about 80 for two years, falls about 40% between 2.7 and 5 years (puberty) to an adult 40–50; about 5,000 synapses lost per second across both hemispheres' V1, mostly on spines | [Bourgeois & Rakic 1993](#ref-bourgeois) |
| Human cortex | Peak density at about 3 months in auditory cortex and after 15 months in prefrontal; elimination ends by about age 12 in auditory and in mid-adolescence in prefrontal; regions are not synchronised in humans, unlike in macaques | [Huttenlocher & Dabholkar 1997](#ref-huttenlocher) |
| Human prefrontal spines | Childhood density two to three times the adult value, falling into the third decade | `literature.md` §1.2 (Petanjek) |
| Mouse barrel cortex, layer 4 | Peak at P19; 40.0% lost from P19 to P29 and 10.9% from P29 to P39; with five intervals, 27%, 15%, …, 7% | [Navlakha et al. 2015](#ref-navlakha), full text read |

**Simulated consequences (Navlakha et al., full text read).** Networks started fully connected and lost the edges carrying the least traffic in ten intervals. In the sparsest networks (about two connections per node), decreasing-rate pruning was 30% more efficient than increasing rates and 20% more efficient than a constant rate. Pruning only at the end was worst. Pruning a dense network was 4.5 times more efficient than growing from a sparse spanning tree, and more than 20 times more fault-tolerant.

**Closing the window.** Chondroitin sulfate proteoglycans condense into perineuronal nets at the end of the visual critical period; dark rearing delays this. Digesting them with chondroitinase ABC in adult rats restored ocular-dominance plasticity ([Pizzorusso et al. 2002](#ref-pizzorusso)). After the window, the wiring diagram is largely fixed while strengths keep changing.

**ML translation.** Overgrow, prune fast, then slowly, then freeze the mask and keep training the weights. GMP's cubic schedule has this shape (`literature.md` §3.3) and freezes the mask at the target. "Reopening" a critical period corresponds to temporarily allowing regrowth.

### 1.6 Whole-neuron death and axon pruning

- **Interneurons.** Bax-dependent apoptosis removes about 40% of developing cortical interneurons, mostly between P7 and P11. Transplanted precursors died at the same cellular age, and the same fraction died across transplant sizes varying 200-fold, which the authors took as evidence of an intrinsic programme or competition among interneurons rather than for an extrinsic trophic factor ([Southwell et al. 2012](#ref-southwell)). Pyramidal-cell activity controls interneuron survival through PTEN signalling, and interneurons with low activity just before the death period are more likely to die ([Wong et al. 2018](#ref-wong2018)).
- **Loss of input kills, but only early.** Removing one cochlea in gerbils during the first postnatal week killed more than half the neurons in the cochlear nucleus on that side. Between P7 and P9 that susceptibility ended abruptly. Later removals shrank neuron cross-sections by about 40% (23% when done at P93) without killing them ([Tierney et al. 1997](#ref-tierney)).
- **Loss of output kills.** The classic neurotrophic results (target removal kills the neurons projecting to it) and the NGF/BDNF punishment results above ([Oppenheim 1991](#ref-oppenheim); [Deppmann et al. 2008](#ref-deppmann)).
- **Axon pruning without cell death.** Neurons remove axon branches, dendrites and synapses without dying, by retraction or by local degeneration, at small scale (local branches) and large scale (stereotyped removal of long collaterals) ([Luo & O'Leary 2005](#ref-luo)). Losing sympathetic axons degenerate under BDNF from the winners ([Singh et al. 2008](#ref-singh)).

**ML translation.** An MLP unit has inputs (its rows of `W_gate` and `W_up`) and outputs (its column of `W_down`). A unit whose output column has been pruned away has lost its "target-derived support" and computes nothing that anyone reads; a unit whose input rows are gone has lost its drive. Either way the whole unit, all three vectors, should go, and its weight budget should be handed back to the layer. The same holds for an attention head and its `q`, `k`, `v`, `o` slices. The developmental window suggests doing this only during the pruning phase. Afterwards, a weak unit should be kept and allowed to shrink, not removed.

### 1.7 Keeping activity in range while synapses disappear

- **In vivo firing-rate homeostasis.** During monocular deprivation in freely behaving rats, V1 firing fell over the first two days and then returned to baseline while the deprivation continued ([Hengen et al. 2013](#ref-hengen2013), abstract-level). After retinal lesions in mice, V1 activity dropped and then rose over 48 hours, with larger mEPSCs in vitro and larger spines in vivo ([Keck et al. 2013](#ref-keck2013)).
- **Intrinsic plasticity.** Two days of activity deprivation raised cortical pyramidal neurons' responsiveness to injected current, through changes in voltage-dependent conductances ([Desai et al. 1999](#ref-desai)). Triesch's model adapts a neuron's intrinsic excitability on information-theoretic grounds; combined with Hebbian plasticity it lets the neuron find heavy-tailed directions in its input ([Triesch 2007](#ref-triesch)).
- **Speed matters.** Homeostasis measured in experiments takes hours to days, but models of Hebbian learning need fast compensation to stay stable. Heterosynaptic depression triggered by high postsynaptic rates is a candidate fast mechanism ([Zenke & Gerstner 2017](#ref-zenke)). Kasai's review notes scaling arrives with a delay of about a day, and that a week of activity block produced no global scaling of spine volume ([Kasai 2023](#ref-kasai2023)).
- **Regulation that prunes.** Chechik and colleagues showed that "neuronal regulation", which holds a neuron's average input field steady, produces weight-dependent synaptic changes that, with suitable parameters, delete the weaker synapses and adjust the survivors. It is near-optimal and keeps performance through heavy pruning ([Chechik et al. 1999](#ref-chechik1999)).

**ML translation.** Hold each unit's output statistics near the teacher's while it loses weights. Three implementations, from cheapest to strongest: the OBS refit after each pruning event (instantaneous, local, per row); a per-unit gain that training can adjust (one scalar per MLP unit or head, cheap but extra parameters to count); and a loss that matches intermediate activations to the teacher's. The last one is SquareHead (§3.5), which has the best measured effect at high sparsity.

### 1.8 Sleep: net growth when awake, selective pruning when asleep

- **The hypothesis.** Learning during wake raises net synaptic strength, which costs energy, lowers signal-to-noise and saturates learning; during sleep, spontaneous activity renormalises net synaptic strength ([Tononi & Cirelli 2014](#ref-tononi)).
- **The anatomy.** In 6,920 synapses reconstructed by 3D EM in mouse motor and sensory cortex, the axon–spine interface was about 18% smaller after sleep than after wake. The change fitted selective scaling: about 80% of synapses scaled down and the largest ones, without recycling endosomes, were spared ([de Vivo et al. 2017](#ref-devivo)).
- **The molecules.** Homer1a accumulates during wake but is kept from synapses by noradrenaline. When noradrenaline falls at sleep onset, Homer1a moves to excitatory synapses and AMPA receptors are removed ([Diering et al. 2017](#ref-diering)).
- **Spines.** In adolescent mice, wake gave a net gain of cortical spines and sleep a net loss ([Maret et al. 2011](#ref-maret)). REM sleep eliminated many spines newly formed during development and after motor learning, and strengthened and kept a subset; REM deprivation impaired both, and the effect depended on dendritic calcium spikes ([Li et al. 2017](#ref-li2017)).
- **Models.** Wake potentiation followed by sleep "down-selection" of synapses that were activated infrequently and fit poorly with existing memories accounts for sleep's benefits on consolidation and integration in simulations ([Nere et al. 2013](#ref-nere)). In artificial networks, an offline phase with local Hebbian rules and noisy input reduced catastrophic forgetting ([Tadros et al. 2022](#ref-tadros)).

**ML translation.** Alternate phases. In "wake", train with a little extra connection budget so useful new weights can appear. In "sleep", run offline on replayed teacher data: downscale or prune everything except a protected top set, and keep the new connections that earned their place. AC/DC (alternating dense and sparse phases, §3.3) is the closest ML method. Substill adds something AC/DC lacks: the sleep phase can re-run the OBS prune and refit on the student's current activations.

### 1.9 Mechanisms as rules

| Mechanism | Decision rule | Training-time ML rule | Section |
|---|---|---|---|
| Single-target competition (NMJ, CF, dLGN) | Inputs to one target compete; winner strengthened before losers removed; reversible until late | Per-row budget; prune on a persistent low score; regrowth allowed until mask freeze | 1.1 |
| Synchrony prevents competition | Correlated inputs coexist; decorrelated ones compete | OBS refit merges correlated inputs | 1.1 |
| Presynaptic arbor size | Spread-out neurons lose everywhere | Per-column budget or row-and-column normalised score | 1.1 |
| Neurotrophin supply and punishment | Shared supply, positive feedback, decay driven by active neighbours, absorbing floor | Per-row proximal shrinkage with a multiplier tracking the budget | 1.2 |
| Caspase/PS tags and CD47/SIRPα | Remove only when tagged and unprotected, within a season | Two-key pruning with hysteresis and a pruning window | 1.3 |
| Kesten size dynamics | Survival probability ∝ size | Magnitude ranking; optional noise | 1.4 |
| Learning-induced turnover | Grow new fast, remove old weak, density unchanged | Prune-and-regrow at a fixed budget | 1.4 |
| Conserved dendritic budget, local scaling | Survivors absorb what was lost, locally | Refit the pruned rows after each event | 1.4 |
| Overproduction, decreasing-rate pruning, critical period | Fast then slow pruning, then freeze | One-shot to an intermediate level, cubic schedule, mask freeze | 1.5 |
| Trophic neuron death | Units without output or input die, only early | Remove MLP units and heads whose weights or contribution vanish; reassign budget | 1.6 |
| Homeostasis | Hold output statistics while inputs change | Refit, per-unit gain, intermediate-feature matching | 1.7 |
| Sleep | Wake growth, sleep downscaling sparing the largest | Alternate growth phases with offline prune and refit | 1.8 |

---

## 2. Theory: how much can be removed, and which rule removes it best

- **Overgrow, then delete the smallest.** With metabolic limits on the number and strength of synapses, memory performance in associative networks is maximised by first overgrowing synapses and then pruning them with "minimal-value" deletion ([Chechik et al. 1998](#ref-chechik1998)). The companion paper shows that neuronal regulation implements this and keeps performance through heavy pruning ([Chechik et al. 1999](#ref-chechik1999)).
- **Optimal storage leaves most synapses at zero.** For a perceptron with excitatory weights storing associations at capacity, the optimal weight distribution has more than 50% silent synapses, and the fraction grows with the required reliability. The measured granule-cell to Purkinje-cell weights fit this distribution, implying about 40,000 stored associations, about 5 kilobytes ([Brunel et al. 2004](#ref-brunel)).
- **Sparsify while learning, not after.** A perceptron learning rule with depression stronger than potentiation is stochastic sub-gradient descent with an L1 penalty on the (non-negative) weights. Balanced learning leaves about 50% of weights at zero; biasing towards depression raises that, especially at low memory load, while information stays only slightly below the balanced case. Pruning after learning, tuned to delete the same number of synapses, lost more information and gave almost no gain in bits per functional synapse, where the imbalanced rule gave a large gain ([Sacramento et al. 2015](#ref-sacramento), full text read; the paper gives these comparisons as figures, not as percentages).
- **Small noisy synapses can be optimal.** If synapse volume is the limited resource, many small, noisy synapses can store more information per unit volume than a few large reliable ones, which accounts for noisy synapses, wide weight distributions and sparse connectivity together ([Varshney et al. 2006](#ref-varshney)).
- **Which connections exist is itself storage.** In sparsely connected cortex, learning-induced changes to the wiring diagram can substantially increase storage capacity, at the cost of more elaborate machinery and slower learning ([Chklovskii et al. 2004](#ref-chklovskii2004)). Structural plasticity in associative memories reaches much higher capacity per synapse than weight plasticity ([Knoblauch et al. 2014](#ref-knoblauch2014)), and its benefit is captured by "effectual connectivity" within memory assemblies ([Knoblauch & Sommer 2016](#ref-knoblauch2016)). In ML terms, the mask carries information; learning it can be worth as much as learning weights (MaskLLM, §3.5).
- **Pruning can improve a trained network but costs flexibility.** RNNs trained on working-memory and bandit tasks, then pruned of their weakest 10% of recurrent connections and retrained, performed better, but learned some new tasks less well ([Averbeck 2022](#ref-averbeck)).
- **Ongoing synaptic noise is compatible with good learning.** If synapses fluctuate, the optimal amount of compensatory plasticity is at most equal to the fluctuations, and a large share of learning-independent change is compatible with accurate gradient-based learning ([Raman & O'Leary 2021](#ref-raman)). Networks with continuous synapse-autonomous rewiring can keep stable function under reward-based learning ([Kappel et al. 2018](#ref-kappel2018)).
- **In ML, the same trade-off is measured.** A 75% sparse model with N non-zeros performs like a dense model with about 2.15N parameters, in both vision and text, and the optimal sparsity grows with training length ([Frantar et al. 2024](#ref-sparsescaling), full text read). Large-sparse beats small-dense at equal non-zeros: on Penn Treebank, a 90% sparse large LSTM (6.6M non-zeros, perplexity 80.24) beats a dense medium one with three times the parameters (19.8M, 83.37) ([Zhu & Gupta 2017](#ref-zhu), full text read).

**How much can be thinned.** Theory puts half or more of the synapses at zero in an optimally storing network, and the brain removes about half of its peak synapses during development. The ML numbers say the same order: lossless or nearly so at 70–80% for models that were overparameterised for their task, with a fast drop beyond 90% (§3).

---

## 3. Machine-learning methods that reach large sparsity during training

### 3.1 Gradual magnitude pruning and its schedule

- **The schedule.** `s_t = s_f + (s_i − s_f)(1 − (t − t_0)/(nΔt))³`, with the mask updated every `Δt` steps; Δt from 100 to 1,000 steps made negligible difference. Pruning should happen while the learning rate is still high enough for the network to recover. Results ([Zhu & Gupta 2017](#ref-zhu), full text read):

| Model | Dense | 80% | 85% | 90% | 95% |
|---|---:|---:|---:|---:|---:|
| PTB LSTM large, perplexity (66M) | 78.45 | 77.52 | 78.31 | 80.24 | 87.83 |
| GNMT 1024 units, EN–DE BLEU (211M) | 26.77 | 26.86 | 26.52 | 26.19 | |

  The authors recommend training a dense model 5–10 times larger than the target and pruning it, rather than pruning the best model by 20 times or more.
- **Simple beats complex at scale.** On a Transformer for WMT English–German and ResNet-50, magnitude pruning matched or beat variational dropout and L0 regularisation; L0 failed on the Transformer according to a summary (*unverified*). Sparse architectures found by pruning could not be trained from scratch to the same accuracy ([Gale et al. 2019](#ref-gale)).
- **Tuning is most of the gain.** A well-tuned GMP matched or beat most BERT pruning methods, in some cases by more than 20 points over previously reported GMP baselines ([Kurtic & Alistarh 2022](#ref-gmpstar)).
- **A large first step.** For BERT pruning during fine-tuning, a first step straight to 50–70% sparsity, then gradual pruning, with learning-rate rewinds at each step and distillation (temperature 5.5, hardness 1.0), beat starting from zero: SQuAD F1 at 97% sparsity rose from 77.2 (start at 0%) to 79.1 (start at 70%). The paper also showed one-shot oBERT without any retraining beating the badly scheduled gradual methods of the "Sparsity May Cry" benchmark up to 80%, which shows how much the schedule matters ([Kurtic et al. 2024](#ref-kurtic2024), full text read; [Liu et al. 2023](#ref-smc)).
- **Insensitive to timing, if long enough.** For ViT-B/16 at 93.75% sparsity, GMP's start, end and update frequency mattered little (45.08–45.33% accuracy) unless the pruning period was too short (44.65%). Starting from a pretrained checkpoint was more than 4 times more data-efficient than sparsifying from scratch at 50–75% sparsity and more than 2 times at 87.5% ([Frantar et al. 2024](#ref-sparsescaling), full text read).

### 3.2 Movement and second-order pruning during training

- **Movement pruning** keeps weights moving away from zero during fine-tuning. BERT-base on SQuAD with 3% of encoder weights: F1 54.5 for magnitude, 73.3 for L0, 76.3 for movement and 79.9 for soft movement; with distillation, soft movement reached 82.3 (dense 88.1). At 10% the methods were closer (magnitude 78.5, soft movement 81.5). Per-matrix and global selection performed about the same ([Sanh et al. 2020](#ref-movement), full text read).
- **oBERT** uses an empirical-Fisher OBS during gradual pruning with distillation. BERT-base, 30 epochs: SQuAD F1 88.31 at 90% (dense 88.54) and 85.98 at 97%; MNLI 83.79 at 90% (dense 84.54) ([Kurtic et al. 2022](#ref-obert), full text read).

### 3.3 Dynamic sparse training (prune and regrow)

`literature.md` §2.1 covers SET, DeepR, RigL and GraNet. New here:

- **Sparse momentum** prunes small weights, moves the freed budget between layers in proportion to each layer's mean momentum, and regrows where momentum is largest ([Dettmers & Zettlemoyer 2019](#ref-sparsemomentum)).
- **Top-KAST** keeps only the top-K weights in the forward pass and a slightly larger set in the backward pass. Transformer-XL on WikiText-103 (dense 18.3 perplexity): 19.8 at 80% forward sparsity, 25.1 at 90% and 32.2 at 95%. On a 69M-parameter enwik8 model, magnitude pruning was slightly better than Top-KAST with a dense backward pass (1.02 against 1.03 bits per character at 80%; dense 1.00) ([Jayakumar et al. 2020](#ref-topkast), full text read).
- **AC/DC** alternates dense and sparse phases. ResNet-50 at 80% sparsity reached 76.45% top-1 and at 98% 68.48% (repository numbers) ([Peste et al. 2021](#ref-acdc)). On T5 it gave results very similar to GMP ([Frantar et al. 2024](#ref-sparsescaling)).
- **Neurons die on their own at high sparsity.** RigL above 90% sparsity removes all inputs of some neurons; at 95% on ResNet-50 about 10.9% of neurons end up with none. SRigL enforces a constant fan-in per neuron and makes this explicit: a neuron with fewer than γ_sal (30%; 95% for ViT) of its allotted weights among the salient ones (top-K by magnitude or by gradient) is removed and its budget goes to the remaining neurons. Without this ablation the constant fan-in hurts badly (ViT-B/16 at 80%: 73.5 without, 77.5 with, RigL 77.9) ([Lasby et al. 2024](#ref-srigl), full text read):

| ImageNet ResNet-50, top-1 (dense 76.7) | 80% | 90% | 95% | 99% |
|---|---:|---:|---:|---:|
| RigL, 1× training | 74.9 | 72.8 | 69.6 | 51.4 |
| SRigL without ablation | 74.8 | 72.6 | 68.8 | 48.7 |
| SRigL with ablation | 75.0 | 72.7 | 69.1 | 51.5 |

- **LLM pre-training.** On LLaMA-style models trained from scratch, plain RigL and SET did worse than a static sparse mask. The new weights get excessive Adam updates (a "cold start"), which causes loss spikes after each topology update. SMET resets the Adam step counter for each regrown weight, ramps its learning rate linearly over a warm-up window, scales the learning rate by density, and stores optimizer state only for active weights ([Xiao et al. 2026](#ref-smet), full text read):

| LLaMA-350M, C4, 2.6B tokens, validation perplexity | density 0.5 | 0.3 | 0.2 | 0.1 |
|---|---:|---:|---:|---:|
| Static sparse | 22.90 | 23.55 | 25.40 | 27.44 |
| RigL | 25.75 | 27.83 | 28.85 | 29.90 |
| SET | 24.71 | 26.38 | 27.87 | 28.96 |
| SMET (random regrowth) | 21.61 | 22.93 | 23.93 | 25.85 |

- **Brain-network link prediction.** Cannistraci-Hebb training regrows links predicted by a network-science rule on paths of length three, soft-samples removals and regrowths, and decays density on a sigmoid schedule. On LLaMA-130M pre-trained on OpenWebText (dense perplexity 19.27), at 90% sparsity: GMP 23.61, CHTss 22.51, SET 24.73. On LLaMA-1B at 70% (dense 14.62): CHTs 14.53, SET 16.37, GMP 31.76, RigL 149.17; the authors attribute RigL's collapse partly to bfloat16 ([Zhang et al. 2025](#ref-cht), full text read). These are the authors' own baselines; the GMP numbers at 1B look poorly tuned.

### 3.4 Lottery tickets and rewinding

- Subnetworks found by iterative magnitude pruning only match the dense network when their weights are rewound to values from early in training, once training has become stable to SGD noise ([Frankle et al. 2020](#ref-lmc)).
- Retraining with the original learning-rate schedule from the final weights ("learning-rate rewinding") beats fine-tuning with a small fixed rate ([Renda et al. 2020](#ref-renda)).
- In pretrained BERT, matching subnetworks exist at 40–90% sparsity at the pretrained weights, and those found with the masked-language-model objective transfer to all downstream tasks ([Chen et al. 2020](#ref-berttickets)).
- The flatness of the loss landscape at the end of training limits how large a fraction can be pruned in each iterative step, and retraining's job is to produce new small weights to prune ([Paul et al. 2023](#ref-paul)).

For an LLM being distilled, rewinding means restarting a short learning-rate warm-up after each pruning event, not rewinding weights.

### 3.5 Recovering pruned LLMs with distillation

| Work | Model, cut | Recovery training | Result |
|---|---|---|---|
| [Kurtic et al. 2023](#ref-kurtic2023), full text read | MPT-7B on GSM8K, one-shot SparseGPT to 40–80% | 2–4 epochs of task fine-tuning with SquareHead (per-layer normalised MSE to the teacher's hidden states, plus the task loss) | 70% and 75% "essentially no loss" against the dense model; 80% loses 7% (INT8). On T5, training with cross-entropy alone or with logit KD became unstable at high sparsity and only SquareHead gave usable models |
| [Agarwalla et al. 2024](#ref-agarwalla), full text read | Llama-2-7B, SparseGPT to 50%, train, then to 70%, train | 45B tokens at 50%, then 100B more at 70% | 96.1% recovery at 50% and 91.8% at 70% on the Llama evaluation suite, against 34.5% for one-shot 70% alone. Non-uniform OWL sparsity helped one-shot but was worse after 80B tokens of retraining (39.0 against 39.8 average) |
| [Sparse-Llama-3.1-8B-2of4](#ref-sparsellama31) | Llama-3.1-8B, SparseGPT 2:4 | 13B tokens of SquareHead distillation | 98.4% recovery on the Open LLM Leaderboard v1 (62.16 against 63.19) |
| [Zimmer et al. PERP](#ref-perp) | OPT, LLaMA-2, Mixtral, 30–70% | Retrain only biases and LayerNorm (0.01–0.05% of parameters) | Matches full retraining at moderate sparsity; at high sparsity full retraining wins |
| [Fang et al. 2024, MaskLLM](#ref-maskllm), full text read | LLaMA-2-7B, 2:4 | Learn the mask only (Gumbel softmax, SparseGPT prior), weights frozen; 2,000 steps at batch 256; 1,280 A100-hours | WikiText-2 perplexity 6.72 against SparseGPT 10.42 and Wanda 11.29 (dense 5.12) |
| [Xia et al. 2024, Sheared LLaMA](#ref-sheared), full text read | LLaMA2-7B to 2.7B and 1.3B (layers, heads, hidden and intermediate dimensions) | Hard-concrete masks with Lagrange multipliers to a target shape, 0.4B tokens; then 50B tokens of continued pre-training with dynamic batch loading | Beat Pythia-1.4B, OpenLLaMA-3B, INCITE-3B and TinyLlama-1.1B, trained on 300B–3T tokens, at about 3% of their compute |
| [Muralidharan et al. 2024, Minitron](#ref-minitron), full text read | Nemotron-4 15B to 8B and 4B (neurons, heads, embedding channels, layers) | Activation-based importance, one-shot prune, logit-KL distillation; 94B tokens for 8B | 4B: MMLU 37.81 pruned from 15B and 42.45 pruned from the 8B, against 26.24 for random init with 400B tokens |
| [Xia et al. 2022, CoFi](#ref-cofi), full text read | BERT-base, heads, hidden units, layers | Hard-concrete masks, Lagrangian, layer-wise distillation | 95% sparse, over 10× speed-up; MNLI 80.6 with 4.4M parameters, against TinyBERT4's 78.8 |
| [Zhang & Papyan 2025, OATS](#ref-oats), full text read | Llama-3-8B, 50% compression, sparse plus low-rank | None | WikiText-2 perplexity 10.87 against SparseGPT 11.95; 60%: 5-shot MMLU 44.46 against 39.48 |

**Minitron's ablations on one-shot against iterative (full text read)** are the most direct published evidence on B0's design:
- Iterative importance estimation (re-scoring between pruning steps) looked better before retraining, but after 1.8B tokens of retraining all three schedules converged to the same validation loss (1.92).
- Removing 16 layers one at a time with 1.8B tokens of distillation after each lost to removing all 16 at once and distilling for the same 30.2B tokens, and still lost when the iterative budget was raised to 86.4B tokens.
- Pruning embedding channels first and then MLP and attention, with retraining in between, lost to pruning all three at once over the same 400 steps.
- Only across large compression ratios did staging win: 15B→8B→4B beat 15B→4B by 12% MMLU, though the staged route also spent the 94B tokens used to train the 8B.

Their conclusion is "prune a model closest to the target size" and "use single-shot importance estimation". These are structured cuts with billions of tokens of retraining; whether they carry to unstructured pruning at 25M tokens is open.

**One-shot gains shrink after distillation.** OWL's advantage reversed after retraining (Agarwalla et al., above). Minitron's iterative scoring advantage vanished after retraining. A 2026 preprint on nested post-training pruning (LADDER) reports that its one-shot advantage at 70–90% largely persists after distillation on four of five models but becomes smaller ([LADDER 2026](#ref-ladder), search summary only). Phase 1's `sensitive` gains are of this one-shot kind and should be expected to shrink.

**Recovery budgets.** The published LLM recoveries at 50–70% used 1.8B to 145B tokens. B0 uses 25M. Every method in §4 should be expected to lose quality at 80–90%; the comparison is relative.

### 3.6 Structured elimination driven by sparsity

- **Group lasso** on filters, channels and layers during training learns hardware-friendly structured sparsity ([Wen et al. 2016](#ref-ssl)). **Network slimming** puts an L1 penalty on batch-norm scale factors and removes the channels whose factors reach zero; multi-pass slimming made VGGNet 20 times smaller ([Liu et al. 2017](#ref-slimming)). **L0 regularisation** with hard-concrete gates learns which units or weights to keep ([Louizos et al. 2018](#ref-l0)); CoFi and Sheared LLaMA add Lagrange multipliers to hit an exact target shape.
- **Heads.** A large share of attention heads can be removed at test time without much loss, and some layers can be cut to one head ([Michel et al. 2019](#ref-michel)).
- **Unit death from weight death.** SRigL (§3.3) shows that unstructured DST removes whole neurons by itself at 90%+, and that making it explicit helps.
- **Recent recovery trick.** OverRep trains an overcomplete recovery module during distillation and merges it algebraically into the compact model, reporting up to 5.5 and 8.4 points over recovery baselines at 25% and 50% structured pruning ([Oh et al. 2026](#ref-overrep), abstract only). It is the "overproduce, then compact" idea applied to the recovery module.
- **Substill's own result.** Deleting MLP units costs Llama-3.2-1B far more than deleting single weights at equal size: at 33% removed and the same distillation, 67% against 96% of quality (`docs/junk.md`). Whole-unit removal should therefore follow weight death, not lead it.

### 3.7 Methods that claim brain inspiration, and their baselines

| Method | Inspiration | Tested on | Against a fair baseline? |
|---|---|---|---|
| [NeuroPrune](#ref-neuroprune) (Findings of ACL 2024) | Preferential attachment, redundant-synapse pruning | BERT, T5, OPT; removes rows of attention and MLP matrices and redundant heads | Competitive with baselines, up to 10× faster training at a given sparsity (abstract) |
| [CHT, CHTs, CHTss](#ref-cht) (2025) | Brain network science, Cannistraci-Hebb link prediction | MLPs, MT Transformers, LLaMA-60M to 1B from scratch | Beats GMP, SET, RigL in the authors' runs at 70–95%; GMP at 1B looks poorly tuned |
| [SMET](#ref-smet) (ICML 2026) | None claimed (DST) | LLaMA 60M–1B, Qwen-0.6B from scratch | Yes: beats static sparse and RigL/SET |
| [Sleep Replay Consolidation](#ref-tadros) (2022) | Sleep | Continual learning, small networks | Forgetting, not compression |
| GraNet, DPAP, NeST, SET, DeepR | Regrowth, spine plasticity, development | Vision, small nets | See `literature.md` §2.5 |

None has been tested on compressing a trained LLM by distillation against one-shot SparseGPT-style pruning plus distillation. As in `literature.md` §2.5, where a brain idea transferred, it did so through an ordinary ML formulation (a schedule, a regrowth score, an optimizer fix).

---

## 4. Algorithms to test

### 4.0 Setting and shared parts

**Model and training.** A decoder-only transformer with SwiGLU MLPs (`W_gate`, `W_up` of shape f×d and `W_down` of shape d×f per layer) and grouped-query attention (`q`, `k`, `v`, `o`). The student starts as a copy of the teacher. Training is B0's: forward-KL distillation, AdamW, warm-up and cosine decay, masked gradients so that pruned weights stay exactly zero. Every arm uses the same number of steps and tokens, and the report includes GPU time. Targets: 70%, 80% and 90% of decoder linear weights.

**Shared components.** Each algorithm below is a choice among these.

- **S (scores).** All are kept as exponential moving averages over training batches, per weight or per row.
  - `S_mag = W_ij² · Â_jj`, with `Â_jj` a running estimate of `E[x_j²]` from the student's own forward passes. This is substill's energy score and costs one squared sum per layer per batch.
  - `S_mov = −W_ij · Σ_t ∂L/∂W_ij`, accumulated movement (Sanh et al.).
  - `S_fish = W_ij² · EMA((∂L/∂W_ij)²)`, a batch-level empirical Fisher (oBERT-style).
  - `S_obs = W_ij² / [Â⁻¹]_jj` with the OBS refit. It needs a calibration pass and an inverse, so it is used only at discrete events.
- **B (budget).** Each output row of each linear layer keeps exactly `k_i(t) = round((1 − s_t)·n_in)` non-zeros, as substill does. This is the homeostatic in-degree.
- **R (regrowth).** Grow, within a row, the pruned entries with the largest `EMA(|∂L/∂W_ij|)` (the dense gradient of the masked weight is available from the backward pass). New weights start at zero. Reset their Adam moments and step counter, and ramp their learning rate linearly over W = 100 steps (SMET). Stop all topology changes at 75% of training.
- **U (unit and head death).** For each MLP unit `u`, its contribution is `c_u = EMA(h_u²) · Σ_i σ_i W_down[i,u]²`, where `h_u` is the gated activation and `σ_i` is either 1 or Phase 1's downstream sensitivity `s_i = E[(∂L/∂y_i)²]` of the `down_proj` output. That makes Phase 1's one useful signal the "target-derived trophic factor" for whole units, which is where it competes across units rather than within a row. Remove unit `u` when `c_u` stays below `τ · median_u(c)` for R consecutive checks, or when fewer than γ of its `W_down` column entries survive (SRigL used γ = 30%). Removal zeroes row `u` of `W_gate` and `W_up` and column `u` of `W_down`, and hands its non-zeros back to the same matrices through R. Attention heads use the head's output energy through `o_proj`; a KV head goes only when all its query heads have gone. Unit death runs only during the pruning phase (§1.6).
- **H (homeostasis).** A SquareHead term: for each decoder layer ℓ, `‖h_ℓ^student − h_ℓ^teacher‖² / ‖h_ℓ^teacher‖²`, averaged over tokens and layers and added to the KL loss with weight 1 (Kurtic et al. 2023). The optional per-unit version matches each MLP unit's mean and variance to the teacher's. The teacher's hidden states come from the forward pass B0 already makes for its logits, so the extra cost is memory for the hidden states plus the MSE.

**Accounting.** Count non-zeros of decoder linear layers after every event, and fail a run whose final count differs from the target. Units and heads removed by U count as their full rows and columns. Any per-unit gain adds parameters and must be counted.

### 4.1 Ranked algorithms

#### 1. Developmental schedule: one-shot to an intermediate level, decreasing-rate pruning with OBS re-solves, then a frozen mask

- **Rule.**
  1. At step 0, prune with substill's one-shot OBS to `s_0`, about 60–70% of the target (for example 50% when the target is 80%). This is the "accelerated first step".
  2. Over the first 60% of training, raise sparsity on the cubic schedule `s_t = s* + (s_0 − s*)(1 − t/0.6T)³` in K = 4–8 events. Pruning is fast early and slow late.
  3. At each event, collect `Â = E[x̃x̃ᵀ]` from the current student on 16–32 calibration sequences and run substill's per-row OBS prune from the current mask to `s_t`, with the closed-form refit of each row's remaining weights. The refit is the "survivors absorb the loss, locally" step (Bourne & Harris; Barnes et al.).
  4. Apply U at each event.
  5. After each event, re-warm the learning rate over about 2% of the remaining steps (learning-rate rewinding).
  6. After 0.6T, freeze the mask and distil to the end (the critical period closes).
  7. Optionally add H, but only if B0 + H is also run.
- **Neuroscience.** Overproduction then decreasing-rate pruning ([Navlakha](#ref-navlakha), [Bourgeois & Rakic](#ref-bourgeois)); winner strengthened before losers removed ([Kano & Watanabe](#ref-kano2019)); local compensation ([Bourne & Harris](#ref-bourne), [Barnes](#ref-barnes)); critical-period closure ([Pizzorusso](#ref-pizzorusso)); trophic unit death inside a window ([Tierney](#ref-tierney), [Southwell](#ref-southwell)).
- **Closest ML and its result.**
  - GMP ([Zhu & Gupta](#ref-zhu)).
  - The accelerated schedule: +1.9 F1 at 97% on BERT ([Kurtic et al. 2024](#ref-kurtic2024)).
  - Staged LLM recovery: 91.8% at 70% for Sparse Llama ([Agarwalla et al.](#ref-agarwalla)); +12% MMLU for staged Minitron 4B ([Muralidharan et al.](#ref-minitron)).
  - Against it: Minitron's one-shot beat iterative within a single compression step at equal tokens.
  - The OBS re-solve during training has no published LLM counterpart that I found.
- **Cost.** K extra substill prune passes plus K calibration forward passes. Each pass is one layer-by-layer OBS run; measure it, but it should be minutes on a 1B model against B0's 71 minutes, so roughly 5–15% extra GPU time.
- **Honest estimate.** The most likely arm to beat B0 at 80–90%. B0 starts those runs from a model that keeps little or none of its quality, and both biology and the LLM results favour staging across large compression ratios. At 70% it is a toss-up (about 35–45%), and at 50% I expect no gain. At 80–90% I put it at about 60%. The main risk is the short budget: at 25M tokens, steps spent at lower sparsity are steps not spent recovering at the target.

#### 2. Wake/sleep rewiring: a small growth budget during training, offline OBS prune-back

- **Rule.**
  1. Start from B0's mask at the target `s*`.
  2. *Wake* phases last P = 500–1,000 steps. Each row may grow up to ρ = 2–5% above its budget, by R every P/4 steps.
  3. *Sleep* events come at the end of each wake phase, until 0.75T. On 16–32 sequences of teacher-sampled or C4 text, recompute `Â` on the student. Per row, protect the top q = 20% of weights by magnitude (de Vivo et al. found the largest synapses spared). Among the rest, old and new alike, keep the best by `S_obs` down to `k_i`, then apply the OBS refit. A DSnoT-style swap test (regrow a pruned entry if it lowers the row's reconstruction error more than the weakest kept entry costs) can run in the same pass.
  4. Apply U at each sleep event.
  5. After the last sleep, freeze the mask.
- **Neuroscience.** Net growth in wake and net loss in sleep, sparing the largest synapses ([Maret](#ref-maret), [de Vivo](#ref-devivo), [Diering](#ref-diering)). REM sleep prunes most new spines and keeps a subset ([Li et al. 2017](#ref-li2017)). Down-selection ([Nere](#ref-nere)). Learning-induced turnover at constant density ([Xu 2009](#ref-xu2009)). Losers that regrow when space frees ([Turney & Lichtman](#ref-turney)).
- **Closest ML and its result.**
  - AC/DC: competitive at high sparsity on ResNet-50; about equal to GMP on T5 ([Peste et al.](#ref-acdc), [Frantar et al.](#ref-sparsescaling)).
  - DSnoT, training-free on LLMs: SparseGPT at 60% on LLaMA-7B improved from 10.41 to 9.65 (`literature.md` §2.1).
  - GraNet (`literature.md` §2.1).
- **Cost.** One substill pass per sleep event (about T/P events) plus growth-budget bookkeeping; similar to Algorithm 1.
- **Honest estimate.** About 40% to beat B0 at 70–80%. The gain will probably show in perplexity first and may not reach the benchmarks, like Phase 1's `sensitive` arm. It composes with Algorithm 1: use 1's schedule up to the target, then 2's cycles.

#### 3. Stabilised gradient regrowth at a fixed budget (RigL with SMET's fixes)

- **Rule.**
  1. Start from B0's mask at `s*`.
  2. Every ΔT = 100 steps until 0.75T, drop in each row the `f_t · k_i` kept weights with the lowest `S_mag` (or `S_mov`), and grow the same number by R. The swap fraction decays as `f_t = f_0 (1 + cos(π t / 0.75T))/2`, with `f_0` = 0.1–0.3 (RigL used 0.3).
  3. Apply U every 10 updates.
  4. There is no refit; regrown weights learn from zero.
- **Neuroscience.** Constant-density turnover ([Xu 2009](#ref-xu2009); `literature.md` §1.2); silent synapses that start at zero weight (`literature.md` §1.1); takeover at the NMJ ([Walsh & Lichtman](#ref-walsh)).
- **Closest ML and its result.**
  - RigL (`literature.md` §2.1).
  - SMET in LLaMA pre-training: plain RigL lost to a static mask (25.75 against 22.90), and SMET won (21.61) ([Xiao et al.](#ref-smet)).
- **Cost.** About one percent: gradient EMAs and top-k per row every 100 steps. Memory for one dense gradient EMA per weight matrix, unless the dense gradient is used directly at update steps, as RigL does.
- **Honest estimate.** About 25–30%. With B0's peak learning rate of 1e-5 and a few thousand steps, a weight regrown from zero cannot grow to the size of the weights around it, so most swaps remove a useful weight to add a negligible one. It needs a higher learning rate for regrown weights (density-aware scaling) or a closed-form initial value, which turns it into Algorithm 2. It is cheap, so run it as the DST control.

#### 4. Two-key pruning with hysteresis (tag and protect)

- **Rule.** This is a pruning score for Algorithms 1–3, not a schedule. A weight is *tagged* when its `S_mag` stays in the bottom 2× of its row's quota for R = 3 consecutive score updates. It is *protected* while its `S_fish` is in the top 10% of its row. At each pruning event, remove only tagged, unprotected weights, in order of `S_mag`. If too few are eligible, relax the protection quantile. A tag clears when the weight leaves the bottom band.
- **Neuroscience.** Caspase-3 or phosphatidylserine tags after weakening, a CD47 "keep" signal for active inputs, and a pruning season set by neuronal SIRPα ([Yu 2025](#ref-yu2025), [Scott-Hewitt](#ref-scotthewitt), [Jiang 2022](#ref-jiang2022); `literature.md` §1.3).
- **Closest ML and its result.** Movement pruning beat magnitude by 25 F1 at 3% density on BERT ([Sanh et al.](#ref-movement)). oBERT's Fisher scores during gradual pruning held 88.3 F1 at 90% ([Kurtic et al. 2022](#ref-obert)). GBLM's gradient term added about 0.06 perplexity one-shot (`literature.md` §2.2). No published hysteresis rule was found.
- **Cost.** One more EMA per weight (the squared gradient), which is the same size as Adam's second moment; the Adam state could be reused as an approximation.
- **Honest estimate.** Small, about 20–30% as an add-on to Algorithm 1. Worth running only once Algorithm 1 works.

#### 5. Competitive shrinkage (neurotrophin supply and punishment)

- **Rule.**
  1. Start from a one-shot cut to `s_0`, as in Algorithm 1.
  2. After each optimizer step, apply a per-row proximal step in output-energy units: `w_ij ← sign(w_ij) · max(|w_ij| − η_t λ_i / √Â_jj, 0)`.
  3. Raise or lower the per-row multiplier by dual ascent so that the row's non-zero count follows Algorithm 1's schedule: `λ_i ← max(0, λ_i + β (nnz_i − k_i(t)) / n_in)`.
  4. A weight that reaches zero is removed for good (the absorbing floor).
  5. At 0.6T, cut any row still above budget by `S_mag`, set `λ = 0`, freeze the mask and train on without shrinkage, which removes the bias towards zero.
  6. Apply U as in Algorithm 1.
- **Neuroscience.** A limited shared supply, punishment of less active inputs, an absorbing floor ([Deppmann](#ref-deppmann), [Je](#ref-je), [van Ooyen](#ref-vanooyen), [Kasai](#ref-kasai2023)). A depression-biased rule is L1 and beats pruning after learning in theory ([Sacramento](#ref-sacramento)).
- **Closest ML and its result.** Soft movement pruning, 79.9 against 54.5 F1 at 3% on BERT ([Sanh et al.](#ref-movement)). Lagrangian control of sparsity in Sheared LLaMA and CoFi. Against it: L0 and variational methods were inconsistent at scale compared with magnitude pruning ([Gale et al.](#ref-gale)).
- **Cost.** About one percent per step.
- **Honest estimate.** About 20–25%. The shrinkage biases every surviving weight in the shrinking rows during the pruning phase, which substill's refit would otherwise get right, and the dual-ascent constants need tuning. Its theoretical appeal (sparsify while learning) is strongest for training from scratch, not for a student that starts as an exact copy of its teacher.

#### 6. Learned topology (masks as stored information)

- **Rule.**
  1. Give each weight of a layer a mask logit, initialised from substill's mask as a prior (MaskLLM used SparseGPT's, with strength α = 3).
  2. Sample hard-concrete or Gumbel masks during distillation and train logits and weights together.
  3. Hold the expected density at the target with a per-layer Lagrange multiplier.
  4. Over the last 25% of steps, anneal to a deterministic top-k per row.
  5. Run U on the final mask.
- **Neuroscience.** Changes to the wiring diagram store information beyond weight changes ([Chklovskii et al. 2004](#ref-chklovskii2004), [Knoblauch et al.](#ref-knoblauch2014)). Connection existence is predicted by function, not proximity (`literature.md` §1.6).
- **Closest ML and its result.** MaskLLM for 2:4: 6.72 against 10.42 perplexity with frozen weights, at 1,280 A100-hours and about 2,000 steps of 256 sequences ([Fang et al.](#ref-maskllm)). Sheared LLaMA and CoFi for structured masks.
- **Cost.** One logit per weight doubles weight memory and adds optimizer state. Unstructured masks on a 1B model are feasible on one GPU; on 8B they are not cheap.
- **Honest estimate.** About 15% at B0's 25M tokens, because mask logits need many more steps than that to move. It is promising at 10× or more the budget, especially for structured or N:M masks.

#### 7. Budget redistribution across rows and layers

- **Rule.** As in Algorithm 3, but freed non-zeros may move between rows within a layer and between layers, in proportion to each row's (or layer's) mean `|momentum|` (sparse momentum). Each row keeps between `0.5 k` and `1.5 k`.
- **Neuroscience.** Heterosynaptic redistribution within a dendrite ([Royer & Paré](#ref-royer), [El-Boustani](#ref-elboustani)); presynaptic arbor budgets ([Kasthuri & Lichtman](#ref-kasthuri2003)).
- **Closest ML and its result.** Sparse momentum ([Dettmers & Zettlemoyer](#ref-sparsemomentum)). Against it: OWL's non-uniform allocation lost after retraining (39.0 against 39.8, [Agarwalla et al.](#ref-agarwalla)). Phase 1's `global` and `sensitive` arms helped perplexity but not benchmarks. Wanda's per-row result (`literature.md` §2.2).
- **Cost.** Low.
- **Honest estimate.** About 15%. Run it only if Algorithms 1–3 show that rows are starving.

#### Not a topology rule but test it first: H, homeostatic feature matching, on B0

Add SquareHead (component H) to B0 and to every arm. Its evidence at high sparsity is the strongest of anything here. On T5 it was the only loss that stayed stable and gave usable models at high sparsity, and it made 70–75% MPT-7B lossless from a one-shot cut ([Kurtic et al. 2023](#ref-kurtic2023)). The production 2:4 Llama-3.1-8B also used it. Against that, Minitron recommends logit-only distillation unless depth is cut substantially, and intermediate-state matching only then. If B0 + H beats B0, then H becomes part of the baseline and the topology arms must beat B0 + H. My estimate that B0 + H beats B0 at 70–80% is about 55%.

### 4.2 Ranked list

| Rank | Algorithm | Chance of beating B0 at equal steps (my estimate) | Extra cost |
|---:|---|---|---|
| — | H on B0 (loss, not topology): test first | About 55% at 70–80% | Teacher hidden states and an MSE |
| 1 | Developmental schedule with OBS re-solves and mask freeze | About 60% at 80–90%; 35–45% at 70% | 5–15% GPU time |
| 2 | Wake/sleep rewiring with offline OBS prune-back | About 40% at 70–80% | Similar to 1 |
| 3 | Stabilised gradient regrowth (RigL plus SMET) | About 25–30% | About 1% |
| 4 | Two-key pruning with hysteresis, as the score inside 1–3 | 20–30% added on top of 1 | One more EMA per weight |
| 5 | Competitive shrinkage (per-row proximal L1 plus dual ascent) | 20–25% | About 1% |
| 6 | Learned masks | About 15% at 25M tokens; higher at 10× the budget | About 2× weight memory |
| 7 | Cross-row and cross-layer budget redistribution | About 15% | Low |

Unit and head death (U) is not ranked. It is how a sparse model becomes smaller and faster in practice, and every arm should run it. Substill's own numbers say it should follow weight death rather than lead it.

### 4.3 Protocol notes

- **Equal budgets.** Equal steps, equal tokens and equal batch for every arm. Report GPU time too, since Algorithms 1 and 2 spend extra time on calibration passes. Run a second budget at 4× the steps for the leading arms to see whether a gain grows or vanishes with training, since several one-shot advantages vanish after retraining (§3.5).
- **Learning rate.** GMP needs pruning while the learning rate is high enough to recover (Zhu & Gupta), but `docs/junk.md` found a 1e-4 peak hurt Llama-3.2-1B's recovery against 1e-5. Sweep the peak rate (1e-5, 3e-5) for B0 and Algorithm 1 alike, and use the per-weight warm-up for regrown weights in Algorithms 2 and 3.
- **Sparsities.** 70%, 80% and 90%. 50% is where every method in §3 shows the smallest gains, and B0 is already strong there.
- **Decision rule.** Fix it in advance, as Phase 1 did: more benchmark quality at a given sparsity on at least two of three models, and no loss beyond the ±1.5-point noise. Perplexity alone does not count, since Phase 1 showed perplexity gains that did not carry to benchmarks.
- **Logging.** Per-layer and per-row sparsity after every event, units and heads removed, the fraction of regrown weights that survive to the end, and loss spikes after topology changes (SMET's failure mode).

---

## 5. Things I could not verify or did not find

- I found no published method that re-runs an OBS prune and refit on the student's current activations during LLM distillation (Algorithms 1 and 2). They may exist under names I did not search.
- I found no direct comparison, on LLMs, of one-shot unstructured pruning plus distillation against gradual unstructured pruning plus distillation at equal tokens. Minitron's comparison is structured; Kurtic et al. (2023) used one-shot for MPT-7B and gradual for T5 and Whisper without comparing the two on the same model.
- Chen & Regehr (2000): the input counts (about a dozen to one to three) come from citing papers.
- Oppenheim (1991): the 20–80% and "up to 50%" death figures come from citing papers, not the review.
- Zuo et al. (2005): the 26% eliminated and 19% formed over 18 months come from an aggregator page.
- Loewenstein et al. (2011): the 3-day and 200-day timescales come from a later summary.
- Xu et al. (2009): "within an hour" comes from one secondary source.
- Hengen et al. (2013): the time course is from the abstract and a summary, not the figures.
- Gale et al. (2019): the statement that L0 failed on the Transformer comes from a summary.
- Van Ooyen & Willshaw (1999): the single-versus-multiple innervation statement is from the authors' 1997 precursor abstract.
- LADDER (2026) and OverRep (2026): abstract or search summary only.
- PERP: venue not confirmed; cited as arXiv.
- Sacramento et al. (2015) give the comparison with pruning after learning as figures, so I could not quote numbers.
- Southwell et al. (2012) and Wong et al. (2018) disagree on whether interneuron death is intrinsic or activity-driven; both are reported as the authors framed them.
- The probability estimates in §4 are my judgement from the evidence above, not measurements.

---

## References

New references only; for anything else see `literature.md`. First initials are given where the search results gave them; otherwise surname and "et al.".

### Neuroscience

- <a id="ref-barnes"></a>Barnes, S. J., Franzoni, E., Jacobsen, R. I., Erdelyi, F., Szabo, G., Clopath, C., Keller, G. B., Keck, T. (2017). Deprivation-induced homeostatic spine scaling in vivo is localized to dendritic branches that have undergone recent spine loss. *Neuron* 96, 871–882. https://pubmed.ncbi.nlm.nih.gov/29107520/
- <a id="ref-bourgeois"></a>Bourgeois, J.-P., Rakic, P. (1993). Changes of synaptic density in the primary visual cortex of the macaque monkey from fetal to adult stage. *J. Neuroscience* 13, 2801–2820. https://pmc.ncbi.nlm.nih.gov/articles/PMC6576672
- <a id="ref-bourne"></a>Bourne, J. N., Harris, K. M. (2011). Coordination of size and number of excitatory and inhibitory synapses results in a balanced structural plasticity along mature hippocampal CA1 dendrites during LTP. *Hippocampus* 21, 354–373. https://pmc.ncbi.nlm.nih.gov/articles/PMC2891364
- <a id="ref-buffelli2002"></a>Buffelli, M., Busetto, G., Cangiano, L., Cangiano, A. (2002). Perinatal switch from synchronous to asynchronous activity of motoneurons: link with synapse elimination. *PNAS* 99, 13200–13205. https://pmc.ncbi.nlm.nih.gov/articles/PMC130610
- <a id="ref-busetto"></a>Busetto, G., Buffelli, M., Tognana, E., Bellico, F., Cangiano, A. (2000). Hebbian mechanisms revealed by electrical stimulation at developing rat neuromuscular junctions. *J. Neuroscience* 20, 685–695. https://www.jneurosci.org/content/jneuro/20/2/685.full.pdf
- <a id="ref-buzsaki"></a>Buzsáki, G., Mizuseki, K. (2014). The log-dynamic brain: how skewed distributions affect network operations. *Nature Reviews Neuroscience* 15, 264–278. https://pmc.ncbi.nlm.nih.gov/articles/PMC4051294
- <a id="ref-carrillo"></a>Carrillo, J., Nishiyama, N., Nishiyama, H. (2013). Dendritic translocation establishes the winner in cerebellar climbing fiber synapse elimination. *J. Neuroscience* 33, 7641–7653. https://pmc.ncbi.nlm.nih.gov/articles/PMC3697481
- <a id="ref-chenregehr"></a>Chen, C., Regehr, W. G. (2000). Developmental remodeling of the retinogeniculate synapse. *Neuron* 28. https://modeldb.science/citations/85914 (cited through later papers)
- <a id="ref-devivo"></a>de Vivo, L., Bellesi, M., Marshall, W., Bushong, E. A., Ellisman, M. H., Tononi, G., Cirelli, C. (2017). Ultrastructural evidence for synaptic scaling across the wake/sleep cycle. *Science* 355, 507–510. https://pubmed.ncbi.nlm.nih.gov/28154076/
- <a id="ref-deppmann"></a>Deppmann, C. D., Mihalas, S., Sharma, N., Lonze, B. E., Niebur, E., Ginty, D. D. (2008). A model for neuronal competition during development. *Science* 320, 369–373. https://pmc.ncbi.nlm.nih.gov/articles/PMC3612357
- <a id="ref-desai"></a>Desai, N. S., Rutherford, L. C., Turrigiano, G. G. (1999). Plasticity in the intrinsic excitability of cortical pyramidal neurons. *Nature Neuroscience* 2, 515–520. https://www.doi.org/10.1038/9165
- <a id="ref-diering"></a>Diering, G. H., et al. (last author Huganir, R. L.) (2017). Homer1a drives homeostatic scaling-down of excitatory synapses during sleep. *Science* 355, 511–515. https://www.ppu.mrc.ac.uk/index.php/node/13586
- <a id="ref-ding2021"></a>Ding, X., et al. (2021). Loss of microglial SIRPα promotes synaptic pruning in preclinical models of neurodegeneration. *Nature Communications* 12, 2030. https://link.springer.com/10.1038/s41467-021-22301-1 (title and article number *unverified*; finding from search summary)
- <a id="ref-elboustani"></a>El-Boustani, S., Ip, J. P. K., Breton-Provencher, V., Knott, G. W., Okuno, H., Bito, H., Sur, M. (2018). Locally coordinated synaptic plasticity of visual cortex neurons in vivo. *Science* 360, 1349–1354. https://pubmed.ncbi.nlm.nih.gov/29930137/
- <a id="ref-favero"></a>Favero, M., Busetto, G., Cangiano, A. (2012). Spike timing plays a key role in synapse elimination at the neuromuscular junction. *PNAS* 109, E1667–E1675. https://pmc.ncbi.nlm.nih.gov/articles/PMC3382556
- <a id="ref-gyorffy"></a>Györffy, B. A., et al. (2018). Local apoptotic-like mechanisms underlie complement-mediated synaptic pruning. *PNAS* 115, 6303–6308. https://pmc.ncbi.nlm.nih.gov/articles/PMC6004452
- <a id="ref-hazan"></a>Hazan, L., Ziv, N. E. (2020). Activity dependent and independent determinants of synaptic size diversity. *J. Neuroscience* 40, 2828–2848. https://pmc.ncbi.nlm.nih.gov/articles/PMC7117895
- <a id="ref-hengen2013"></a>Hengen, K. B., Lambo, M. E., Van Hooser, S. D., Katz, D. B., Turrigiano, G. G. (2013). Firing rate homeostasis in visual cortex of freely behaving rodents. *Neuron* 80, 335–342. https://pmc.ncbi.nlm.nih.gov/articles/PMC3816084
- <a id="ref-huttenlocher"></a>Huttenlocher, P. R., Dabholkar, A. S. (1997). Regional differences in synaptogenesis in human cerebral cortex. *J. Comparative Neurology* 387, 167–178. https://scilit.com/publications/c638ce5f9a031cd2c185b1900e38d940
- <a id="ref-je"></a>Je, H. S., Yang, F., Ji, Y., Nagappan, G., Hempstead, B. L., Lu, B. (2012). Role of pro-brain-derived neurotrophic factor (proBDNF) to mature BDNF conversion in activity-dependent competition at developing neuromuscular synapses. *PNAS* 109, 15924–15929. https://pmc.ncbi.nlm.nih.gov/articles/PMC3465384
- <a id="ref-jiang2022"></a>Jiang, D., Burger, C. A., Akhanov, V., Liang, J. H., Mackin, R. D., Albrecht, N. E., et al. (2022). Neuronal signal-regulatory protein alpha drives microglial phagocytosis by limiting microglial interaction with CD47 in the retina. *Immunity* 55, 2318–2335. https://pmc.ncbi.nlm.nih.gov/articles/PMC9772037
- <a id="ref-kano2019"></a>Kano, M., Watanabe, T. (2019). Developmental synapse remodeling in the cerebellum and visual thalamus. *F1000Research* 8, F1000 Faculty Rev-1191. https://pmc.ncbi.nlm.nih.gov/articles/PMC6662676/ (read through the first 100,000 characters)
- <a id="ref-kasai2023"></a>Kasai, H. (2023). Unraveling the mysteries of dendritic spine dynamics: five key principles shaping memory and cognition. *Proceedings of the Japan Academy, Series B* 99, 254–305. https://www.jstage.jst.go.jp/article/pjab/99/8/99_pjab.99.018/_html/-char/en (read in part; see also Kasai, Ziv, Okazaki, Yagishita, Toyoizumi (2021), Spine dynamics in the brain, mental disorders and artificial neural networks, *Nature Reviews Neuroscience* 22, 407–422, https://pubmed.ncbi.nlm.nih.gov/34050339/, abstract only)
- <a id="ref-kasthuri2003"></a>Kasthuri, N., Lichtman, J. W. (2003). The role of neuronal identity in synaptic competition. *Nature* 424, 426–430. https://www.nature.com/articles/nature01836
- <a id="ref-keck2013"></a>Keck, T., Keller, G. B., Jacobsen, R. I., Eysel, U. T., Bonhoeffer, T., Hübener, M. (2013). Synaptic scaling and homeostatic plasticity in the mouse visual cortex in vivo. *Neuron* 80, 327–334. https://pmc.ncbi.nlm.nih.gov/articles/PMC3859303
- <a id="ref-li2017"></a>Li, W., Ma, L., Yang, G., Gan, W.-B. (2017). REM sleep selectively prunes and maintains new synapses in development and learning. *Nature Neuroscience* 20, 427–437. https://pubmed.ncbi.nlm.nih.gov/28092659/
- <a id="ref-loewenstein"></a>Loewenstein, Y., Kuras, A., Rumpel, S. (2011). Multiplicative dynamics underlie the emergence of the log-normal distribution of spine sizes in the neocortex in vivo. *J. Neuroscience* 31, 9481–9488. https://pmc.ncbi.nlm.nih.gov/articles/PMC6623170
- <a id="ref-luo"></a>Luo, L., O'Leary, D. D. M. (2005). Axon retraction and degeneration in development and disease. *Annual Review of Neuroscience* 28, 127–156. https://www.annualreviews.org/doi/abs/10.1146/annurev.neuro.28.061604.135632
- <a id="ref-maret"></a>Maret, S., Faraguna, U., Nelson, A. B., Cirelli, C., Tononi, G. (2011). Sleep and waking modulate spine turnover in the adolescent mouse cortex. *Nature Neuroscience* 14, 1418–1420. https://doi.org/10.1038/NN.2934
- <a id="ref-matsuzaki2004"></a>Matsuzaki, M., Honkura, N., Ellis-Davies, G. C. R., Kasai, H. (2004). Structural basis of long-term potentiation in single dendritic spines. *Nature* 429, 761–766. https://doi.org/10.1038/nature02617
- <a id="ref-mikuni"></a>Mikuni, T., et al. (2013). Arc/Arg3.1 is a postsynaptic mediator of activity-dependent synapse elimination in the developing cerebellum. *Neuron* 78, 1024–1035. https://pmc.ncbi.nlm.nih.gov/articles/PMC3773328
- <a id="ref-navlakha"></a>Navlakha, S., Barth, A. L., Bar-Joseph, Z. (2015). Decreasing-rate pruning optimizes the construction of efficient and robust distributed networks. *PLoS Computational Biology* 11, e1004347. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004347 (full text read for the numbers here)
- <a id="ref-nere"></a>Nere, A., Hashmi, A., Cirelli, C., Tononi, G. (2013). Sleep-dependent synaptic down-selection (I): modeling the benefits of sleep on memory consolidation and integration. *Frontiers in Neurology* 4, 143. https://www.frontiersin.org/articles/10.3389/fneur.2013.00143/full
- <a id="ref-oppenheim"></a>Oppenheim, R. W. (1991). Cell death during development of the nervous system. *Annual Review of Neuroscience* 14, 453–501. https://pubmed.ncbi.nlm.nih.gov/2031577/
- <a id="ref-pizzorusso"></a>Pizzorusso, T., et al. (2002). Reactivation of ocular dominance plasticity in the adult visual cortex. *Science* 298, 1248. https://insight.jci.org/references/scholar/3334/B35 (abstract-level only)
- <a id="ref-royer"></a>Royer, S., Paré, D. (2003). Conservation of total synaptic weight through balanced synaptic depression and potentiation. *Nature* 422, 518–522. https://www.nature.com/articles/nature01530
- <a id="ref-scotthewitt"></a>Scott-Hewitt, N., Perrucci, F., Morini, R., Erreni, M., Mahoney, M., Witkowska, A., Carey, A., Faggiani, E., Schuetz, L. T., Mason, S., Tamborini, M., et al. (last authors Matteoli, M., Stevens, B.) (2020). Local externalization of phosphatidylserine mediates developmental synaptic pruning by microglia. *EMBO Journal* 39, e105380. https://pmc.ncbi.nlm.nih.gov/articles/PMC7429741
- <a id="ref-singh"></a>Singh, K. K., Park, K. J., Hong, E. J., Kramer, B. M., Greenberg, M. E., Kaplan, D. R., Miller, F. D. (2008). Developmental axon pruning mediated by BDNF-p75NTR-dependent axon degeneration. *Nature Neuroscience* 11, 649–658. https://www.pubmed.gov/18382462/
- <a id="ref-southwell"></a>Southwell, D. G., et al. (2012). Intrinsically determined cell death of developing cortical interneurons. *Nature* 491, 109–113. https://pmc.ncbi.nlm.nih.gov/articles/3726009
- <a id="ref-statman"></a>Statman, A., et al. (2014). Synaptic size dynamics as an effectively stochastic process. *PLoS Computational Biology* 10, e1003846. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4183425/
- <a id="ref-tierney"></a>Tierney, T. S., Russell, F. A., Moore, D. R. (1997). Susceptibility of developing cochlear nucleus neurons to deafferentation-induced death abruptly ends just before the onset of hearing. *J. Comparative Neurology* 378, 295–306. https://research.manchester.ac.uk/en/publications/susceptibility-of-developing-cochlear-nucleus-neurons-to-deaffere/
- <a id="ref-tononi"></a>Tononi, G., Cirelli, C. (2014). Sleep and the price of plasticity: from synaptic and cellular homeostasis to memory consolidation and integration. *Neuron* 81, 12–34. https://pubmed.ncbi.nlm.nih.gov/24411729/
- <a id="ref-turney"></a>Turney, S. G., Lichtman, J. W. (2012). Reversing the outcome of synapse elimination at developing neuromuscular junctions in vivo: evidence for synaptic competition and its mechanism. *PLoS Biology* 10, e1001352. https://pubmed.ncbi.nlm.nih.gov/22745601/
- <a id="ref-uesaka"></a>Uesaka, N., Uchigashima, M., Mikuni, T., et al. (last author Kano, M.) (2014). Retrograde semaphorin signaling regulates synapse elimination in the developing mouse brain. *Science* 344, 1020–1023. https://doi.org/10.1126/science.1252514 (findings from search summaries and the review by [Kano & Watanabe 2019](#ref-kano2019); full text not read)
- <a id="ref-walsh"></a>Walsh, M. K., Lichtman, J. W. (2003). In vivo time-lapse imaging of synaptic takeover associated with naturally occurring synapse elimination. *Neuron* 37, 67–73. https://lichtmanlab.fas.harvard.edu/2003.md
- <a id="ref-wang2020"></a>Wang, C., Yue, H., et al. (2020). Microglia mediate forgetting via complement-dependent synaptic elimination. *Science* 367, 688–694. https://www.pubmed.gov/32029629/
- <a id="ref-weinhard"></a>Weinhard, L., et al. (last author Gross, C. T.) (2018). Microglia remodel synapses by presynaptic trogocytosis and spine head filopodia induction. *Nature Communications* 9, 1228. https://pmc.ncbi.nlm.nih.gov/articles/5964317/
- <a id="ref-wong2018"></a>Wong, F. K., Bercsenyi, K., Sreenivasan, V., Portalés, A., Fernández-Otero, M., Marín, O. (2018). Pyramidal cell regulation of interneuron survival sculpts cortical networks. *Nature* 557, 668–673. https://www.nature.com/articles/s41586-018-0139-6.pdf
- <a id="ref-xu2009"></a>Xu, T., Yu, X., Perlik, A. J., Tobin, W. F., Zweig, J. A., Tennant, K., Jones, T., Zuo, Y. (2009). Rapid formation and selective stabilization of synapses for enduring motor memories. *Nature* 462, 915–919. https://pmc.ncbi.nlm.nih.gov/articles/PMC2844762
- <a id="ref-yang2009jcb"></a>Yang, F., et al. (last author Lu, B.) (2009). Pro-BDNF-induced synaptic depression and retraction at developing neuromuscular synapses. *J. Cell Biology* 185, 727. https://rupress.org/jcb/article/185/4/727/35157/Pro-BDNF-induced-synaptic-depression-and
- <a id="ref-yasumatsu"></a>Yasumatsu, N., Matsuzaki, M., Miyazaki, T., Noguchi, J., Kasai, H. (2008). Principles of long-term dynamics of dendritic spines. *J. Neuroscience* 28, 13592–13608. https://scilit.com/publications/2aee6ade3967454f7fae559424d85c03
- <a id="ref-yu2025"></a>Yu, Z., Gutu, A., Kim, N., O'Shea, E. K. (2025). Activity-dependent synapse elimination requires caspase-3 activation. *eLife* (reviewed preprint 101779). https://elifesciences.org/articles/101779
- <a id="ref-zuo2005"></a>Zuo, Y., Lin, A., Chang, P., Gan, W.-B. (2005). Development of long-term dendritic spine stability in diverse regions of cerebral cortex. *Neuron* 46, 181–189. https://alzforum.org/papers/development-long-term-dendritic-spine-stability-diverse-regions-cerebral-cortex

### Theory and computational models

- <a id="ref-averbeck"></a>Averbeck, B. B. (2022). Pruning recurrent neural networks replicates adolescent changes in working memory and reinforcement learning. *PNAS* 119, e2121331119. https://pmc.ncbi.nlm.nih.gov/articles/PMC9295803
- <a id="ref-brunel"></a>Brunel, N., Hakim, V., Isope, P., Nadal, J.-P., Barbour, B. (2004). Optimal information storage and the distribution of synaptic weights: perceptron versus Purkinje cell. *Neuron* 43, 745–757. https://www.phys.ens.psl.eu/~hakim/04neuron.pdf
- <a id="ref-chechik1998"></a>Chechik, G., Meilijson, I., Ruppin, E. (1998). Synaptic pruning in development: a computational account. *Neural Computation* 10, 1759–1777. https://mlanthology.org/neco/1998/chechik1998neco-synaptic
- <a id="ref-chechik1999"></a>Chechik, G., Meilijson, I., Ruppin, E. (1999). Neuronal regulation: a mechanism for synaptic pruning during brain maturation. *Neural Computation* 11, 2061–2080. https://mlanthology.org/neco/1999/chechik1999neco-neuronal (precursor: NIPS 1998, https://papers.nips.cc/paper/1998/hash/98986c005e5def2da341b4e0627d4712-Abstract.html)
- <a id="ref-chklovskii2004"></a>Chklovskii, D. B., Mel, B. W., Svoboda, K. (2004). Cortical rewiring and information storage. *Nature* 431, 782–788. https://doi.org/10.1038/NATURE03012
- <a id="ref-kappel2018"></a>Kappel, D., Legenstein, R., Habenschuss, S., Hsieh, M., Maass, W. (2018). A dynamic connectome supports the emergence of stable computational function of neural circuits through reward-based learning. *eNeuro* 5, ENEURO.0301-17.2018. https://www.eneuro.org/content/5/2/ENEURO.0301-17.2018
- <a id="ref-knoblauch2014"></a>Knoblauch, A., Körner, E., Körner, U., Sommer, F. T. (2014). Structural synaptic plasticity has high memory capacity and can explain graded amnesia, catastrophic forgetting, and the spacing effect. *PLoS ONE* 9, e96485. https://redwood.berkeley.edu/wp-content/uploads/2018/01/knoblauch2014structural.pdf
- <a id="ref-knoblauch2016"></a>Knoblauch, A., Sommer, F. T. (2016). Structural plasticity, effectual connectivity, and memory in cortex. *Frontiers in Neuroanatomy* 10, 63. https://www.frontiersin.org/articles/10.3389/fnana.2016.00063/text
- <a id="ref-raman"></a>Raman, D. V., O'Leary, T. (2021). Optimal plasticity for memory maintenance during ongoing synaptic change. *eLife* 10, e62912. https://elifesciences.org/articles/62912
- <a id="ref-sacramento"></a>Sacramento, J., Wichert, A., van Rossum, M. C. W. (2015). Energy efficient sparse connectivity from imbalanced synaptic plasticity rules. *PLoS Computational Biology* 11, e1004265. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004265 (full text read)
- <a id="ref-tadros"></a>Tadros, T., Krishnan, G. P., Ramyaa, R., Bazhenov, M. (2022). Sleep-like unsupervised replay reduces catastrophic forgetting in artificial neural networks. *Nature Communications* 13. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9755223/
- <a id="ref-triesch"></a>Triesch, J. (2007). Synergies between intrinsic and synaptic plasticity mechanisms. *Neural Computation* 19, 885–909. https://scilit.com/publications/89f19c67cfda4fe565d4889a63a44e96
- <a id="ref-vanooyen"></a>van Ooyen, A., Willshaw, D. J. (1999). Competition for neurotrophic factor in the development of nerve connections. *Proc. Royal Society B* 266, 883–892. https://pmc.ncbi.nlm.nih.gov/articles/PMC1689926
- <a id="ref-vanrossum"></a>van Rossum, M. C. W., Bi, G. Q., Turrigiano, G. G. (2000). Stable Hebbian learning from spike timing-dependent plasticity. *J. Neuroscience* 20, 8812–8821. https://pubmed.ncbi.nlm.nih.gov/11102489/
- <a id="ref-varshney"></a>Varshney, L. R., Sjöström, P. J., Chklovskii, D. B. (2006). Optimal information storage in noisy synapses under resource constraints. *Neuron* 52, 409–423. https://repository.cshl.edu/id/eprint/22922/
- <a id="ref-zenke"></a>Zenke, F., Gerstner, W. (2017). Hebbian plasticity requires compensatory processes on multiple timescales. *Phil. Trans. Royal Society B* 372, 20160259. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5247595/

### Machine learning

- <a id="ref-agarwalla"></a>Agarwalla, A., Gupta, A., Marques, A., Pandit, S., Goin, M., Kurtic, E., Leong, K., Nguyen, T., Salem, M., Alistarh, D., Lie, S., Kurtz, M. (2024). Enabling high-sparsity foundational Llama models with efficient pretraining and deployment. arXiv:2405.03594. https://arxiv.org/abs/2405.03594 (full text read)
- <a id="ref-berttickets"></a>Chen, T., Frankle, J., Chang, S., Liu, S., Zhang, Y., Wang, Z., Carbin, M. (2020). The lottery ticket hypothesis for pre-trained BERT networks. *NeurIPS 2020*. https://arxiv.org/abs/2007.12223
- <a id="ref-sparsemomentum"></a>Dettmers, T., Zettlemoyer, L. (2019). Sparse networks from scratch: faster training without losing performance. arXiv:1907.04840. https://arxiv.org/abs/1907.04840
- <a id="ref-maskllm"></a>Fang, G., et al. (2024). MaskLLM: learnable semi-structured sparsity for large language models. *NeurIPS 2024*. https://arxiv.org/html/2409.17481v2 (full text read for the numbers here; author list *unverified*)
- <a id="ref-lmc"></a>Frankle, J., Dziugaite, G. K., Roy, D. M., Carbin, M. (2020). Linear mode connectivity and the lottery ticket hypothesis. *ICML 2020*. https://proceedings.mlr.press/v119/frankle20a.html
- <a id="ref-sparsescaling"></a>Frantar, E., Riquelme, C., Houlsby, N., Alistarh, D., Evci, U. (2024). Scaling laws for sparsely-connected foundation models. *ICLR 2024*. https://arxiv.org/abs/2309.08520 (full text read)
- <a id="ref-gale"></a>Gale, T., Elsen, E., Hooker, S. (2019). The state of sparsity in deep neural networks. arXiv:1902.09574. https://arxiv.org/abs/1902.09574
- <a id="ref-topkast"></a>Jayakumar, S. M., Pascanu, R., Rae, J. W., Osindero, S., Elsen, E. (2020). Top-KAST: Top-K Always Sparse Training. *NeurIPS 2020*. https://arxiv.org/abs/2106.03517 (full text read)
- <a id="ref-gmpstar"></a>Kurtic, E., Alistarh, D. (2022). GMP*: well-tuned gradual magnitude pruning can outperform most BERT-pruning methods. arXiv:2210.06384. https://arxiv.org/abs/2210.06384v3
- <a id="ref-obert"></a>Kurtic, E., Campos, D., Nguyen, T., Frantar, E., Kurtz, M., Fineran, B., Goin, M., Alistarh, D. (2022). The Optimal BERT Surgeon: scalable and accurate second-order pruning for large language models. *EMNLP 2022*. https://arxiv.org/abs/2203.07259 (full text read)
- <a id="ref-kurtic2023"></a>Kurtic, E., Kuznedelev, D., Frantar, E., Goin, M., Alistarh, D. (2023). Sparse fine-tuning for inference acceleration of large language models. arXiv:2310.06927. https://arxiv.org/abs/2310.06927v2 (full text read)
- <a id="ref-kurtic2024"></a>Kurtic, E., Hoefler, T., Alistarh, D. (2024). How to prune your language model: recovering accuracy on the "Sparsity May Cry" benchmark. *CPAL 2024*, PMLR 234. https://proceedings.mlr.press/v234/kurtic24a.html (full text read at arXiv:2312.13547)
- <a id="ref-ladder"></a>Building a nested LADDER for LLM unstructured post-training pruning (2026). arXiv:2610.28773. https://arxiv.org/pdf/2610.28773 (search summary only; authors not recorded)
- <a id="ref-srigl"></a>Lasby, M., Golubeva, A., Evci, U., Nica, M., Ioannou, Y. (2024). Dynamic sparse training with structured sparsity. *ICLR 2024*. https://arxiv.org/html/2305.02299v4 (full text read)
- <a id="ref-smc"></a>Liu, S., et al. (2023). Sparsity May Cry: let us fail (current) sparse neural networks together! *ICLR 2023*. https://arxiv.org/abs/2303.02141
- <a id="ref-slimming"></a>Liu, Z., Li, J., Shen, Z., Huang, G., Yan, S., Zhang, C. (2017). Learning efficient convolutional networks through network slimming. *ICCV 2017*. https://arxiv.org/abs/1708.06519
- <a id="ref-l0"></a>Louizos, C., Welling, M., Kingma, D. P. (2018). Learning sparse neural networks through L0 regularization. *ICLR 2018*. https://arxiv.org/abs/1712.01312 (venue from memory)
- <a id="ref-michel"></a>Michel, P., Levy, O., Neubig, G. (2019). Are sixteen heads really better than one? *NeurIPS 2019*. https://arxiv.org/abs/1905.10650
- <a id="ref-minitron"></a>Muralidharan, S., Sreenivas, S. T., Joshi, R., Chochowski, M., Patwary, M., Shoeybi, M., Catanzaro, B., Kautz, J., Molchanov, P. (2024). Compact language models via pruning and knowledge distillation. *NeurIPS 2024*. https://arxiv.org/abs/2407.14679 (full text read)
- <a id="ref-neuroprune"></a>Dhurandhar, A., Pedapati, T., Luss, R., Dan, S., Lozano, A., Das, P., Kollias, G. (2024). NeuroPrune: a neuro-inspired topological sparse training algorithm for large language models. *Findings of ACL 2024*, 2416–2430. https://aclanthology.org/2024.findings-acl.142
- <a id="ref-overrep"></a>Oh, S., Lee, D., Ryu, J. (2026). Train overcomplete, deploy compact: scaling recovery capacity for structured LLM pruning. *EMNLP 2026*. https://arxiv.org/abs/2609.06974 (abstract only)
- <a id="ref-paul"></a>Paul, M., Chen, F., Larsen, B. W., Frankle, J., Ganguli, S., Dziugaite, G. K. (2023). Unmasking the lottery ticket hypothesis: what's encoded in a winning ticket's mask? *ICLR 2023*. https://arxiv.org/abs/2210.03044
- <a id="ref-acdc"></a>Peste, A., Iofinova, E., Vladu, A., Alistarh, D. (2021). AC/DC: alternating compressed/decompressed training of deep neural networks. *NeurIPS 2021*. https://arxiv.org/abs/2106.12379 (ResNet-50 numbers from the authors' repository, https://github.com/IST-DASLab/ACDC)
- <a id="ref-renda"></a>Renda, A., Frankle, J., Carbin, M. (2020). Comparing rewinding and fine-tuning in neural network pruning. *ICLR 2020*. https://arxiv.org/abs/2003.02389
- <a id="ref-movement"></a>Sanh, V., Wolf, T., Rush, A. M. (2020). Movement pruning: adaptive sparsity by fine-tuning. *NeurIPS 2020*. https://arxiv.org/abs/2005.07683 (full text read)
- <a id="ref-sparsellama31"></a>Red Hat AI / Neural Magic (2024). Sparse-Llama-3.1-8B-2of4 model card. https://huggingface.co/RedHatAI/Sparse-Llama-3.1-8B-2of4
- <a id="ref-ssl"></a>Wen, W., Wu, C., Wang, Y., Chen, Y., Li, H. (2016). Learning structured sparsity in deep neural networks. *NeurIPS 2016*. https://arxiv.org/abs/1608.03665
- <a id="ref-cofi"></a>Xia, M., Zhong, Z., Chen, D. (2022). Structured pruning learns compact and accurate models (CoFi). *ACL 2022*. https://arxiv.org/abs/2204.00408 (abstract table read)
- <a id="ref-sheared"></a>Xia, M., Gao, T., Zeng, Z., Chen, D. (2024). Sheared LLaMA: accelerating language model pre-training via structured pruning. *ICLR 2024*. https://arxiv.org/abs/2310.06694 (full text read in part)
- <a id="ref-smet"></a>Xiao, Q., Wu, B., Okanovic, P., Sternal, T., van Keulen, M., Mocanu, E., Pechenizkiy, M., Mocanu, D. C., Hoefler, T. (2026). Memory-efficient LLM training with dynamic sparsity: from stability to practical scaling. *ICML 2026*. https://arxiv.org/abs/2606.00888 (full text read; `literature.md` had only the abstract)
- <a id="ref-cht"></a>Zhang, Y., et al. (last author Cannistraci, C. V.) (2025). Brain network science modelling of sparse neural networks enables Transformers and LLMs to perform as fully connected (earlier title: Brain-inspired sparse training enables Transformers and LLMs to perform as fully connected). arXiv:2501.19107. https://arxiv.org/html/2501.19107v4 (full text read for the tables used)
- <a id="ref-oats"></a>Zhang, S., Papyan, V. (2025). OATS: outlier-aware pruning through sparse and low rank decomposition. *ICLR 2025*. https://arxiv.org/html/2409.13652v3 (full text read for the numbers used)
- <a id="ref-perp"></a>Zimmer, M., Andoni, M., Spiegel, C., Pokutta, S. (2023, revised 2025). PERP: rethinking the prune-retrain paradigm in the era of LLMs. arXiv:2312.15230. https://arxiv.org/abs/2312.15230 (abstract and parts of the text read)
- <a id="ref-zhu"></a>Zhu, M., Gupta, S. (2017). To prune, or not to prune: exploring the efficacy of pruning for model compression. arXiv:1710.01878. https://arxiv.org/abs/1710.01878 (full text read)

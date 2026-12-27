# Silent: do some MLP units almost never fire?

Cortical neurons fire sparsely (under 1% active at once, Lennie 2003). LLM MLPs tolerate about
50% activation sparsity by thresholding (CATS, Lee et al. 2024), but that skips weights per
token; only a unit that is quiet for nearly every token lets its weights be *removed*. From
the third literature review (`../literature_mechanisms.md`, §3).

## Step 1 (`count.py`, no training)

Per MLP layer: the CATS threshold (median |activation|), each unit's firing frequency above it
on about 400k tokens of C4 and WikiText-2, and the share of the down projection's saliency
(`E[h^2] ||W_down[:, a]||^2`) held by units firing on fewer than 0.1%, 1% and 5% of tokens.

**Rule (fixed before the runs):** step 2 (gradual pruning with a per-layer top-k MLP and
removal of persistently silent units, budget returned to the other rows) runs only if, on
Llama-3.2-1B or Qwen2.5-0.5B, at least 5% of units fire on fewer than 0.1% of tokens in most
layers.

**Result (2026-12-26): fails; step 2 does not run.** No layer of either model comes near the
bar. Of Llama-3.2-1B's 131,072 MLP units, one fires on fewer than 1% of tokens (about 393k
tokens); of Qwen2.5-0.5B's 116,736, one as well (five below 5%). The rarest-firing 0.1% of a
typical layer's units still fire on 15–37% of tokens. The few rare units are the opposite of
junk: Llama's one, in its last layer, holds 15% of that layer's down-projection saliency, and
Qwen's, in layer 21, holds 58%. They are the "massive activation" units that fire seldom but
hugely. Activation sparsity in these models is a per-token speed tool, not a way to store
fewer weights, as the literature review expected.

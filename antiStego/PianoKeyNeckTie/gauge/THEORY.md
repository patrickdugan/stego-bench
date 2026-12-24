# PianoKeyNeckTie III — Gauge Invariance and Cross-Visit Observability (`PKNT-GAUGE-01`)

**Companion to:** `BPD–PKNT-GAUGE-01` on `MoralityLabAI/BPD` review branch `research/bpd-pknt-gauge-01` (see `CROSS_REFERENCES.json` for exact commit pins).
**Frozen PKNT III anchor:** `patrickdugan/stego-bench@a10e2082f8a6e43c561a46a777489f7f97d0f963` (`antiStego/PianoKeyNeckTie/{gain,conditioned}`). Zero frozen files in `gain/` or `conditioned/` are modified.

---

## 1. Question

PianoKeyNeckTie III (`conditioned/README.md`) showed that across four frozen 44-parameter tied attention+MLP transformers, an irrelevant cache input $d \in \{-1, +1\}$ changes a later binary decision in **5 of 192** matched comparisons under a common opposite-cue continuation ($-c$) after cache withdrawal, while producing **0 of 192** disagreements under query-only withdrawal or aligned cue ($+c$). It also certified exact `score_runs` boundary counts, 2D query affine separability (47/48 separated with prefix; 1 crossing exception at Seed 3, Cache, prefix `+-` solved by a two-line strip), 6-bit prefix-rounding sufficiency, and secant $\ell_\infty$ gain-obstruction ratios exceeding $1.07$.

This companion study asks three precise gauge-theoretic questions linking PKNT III to BPD's causal observable quotients and LSA-02's typed recurrence calculus:

1. **Invariance under legitimate coordinate changes:** Which PKNT III and BPD observables remain strictly invariant under the full admissible symmetry group $\mathcal{G}_{\text{PKNT}}$ of the 44-parameter recurrent cell, and which ones **fail** invariance unless a metric or input-coordinate contract is transported covariantly?
2. **Cross-visit validity (diagonal consistency):** Does the observable quotient remain valid across all five recurrent visits ($t = 0, \dots, 4$) under tied gauge transformations, and what breaks when visit assignments violate diagonal consistency ($g_t \neq g_{t'}$ on the tied block)?
3. **Separating functionally significant state differences from harmless coordinate changes:** Can an independent, search-free CPU audit cleanly separate harmless basis changes from the 5 functionally significant PKNT III opposite-cue state differences?

---

## 2. Exact Admissible Symmetry Group of the PKNT III Cell

In `gain/model.py`, the 44 rational parameters (denominator $4096$) define a tied recurrent step on query $h_t \in \mathbb{R}^2$ with optional cache $(k_c, v_c) = ((c, d) \cdot k, (c, d) \cdot v)$ and fresh prompt $(p k_0, p v_0)$:
$$q_{\text{val}} = h \cdot q + q_b, \qquad s = h + \mathrm{Attn}(q_{\text{val}}, \text{slots}) \cdot o, \qquad h_{t+1} = s + \sum_{j=0}^{5} \tanh(s \cdot W_{\cdot j} + b_j)\, U_{j \cdot} + d,$$
with scalar score readout $\mathrm{score}(h) = h \cdot r + r_b$.

With explicit input interface $(E_{\text{in}}, k_{\text{ext}}, v_{\text{ext}})$ (equal to $(I_2, k, v)$ in the original coordinates), the exact admissible tied symmetry group is
$$\mathcal{G}_{\text{PKNT}} = B_6 \times (\mathbb{Q}^\times)^2 \times \mathrm{GL}_2(\mathbb{Q}),$$
acting identically across all visits $t \in \{0, 1, 2, 3, 4\}$ (enforcing `ListIso` diagonal consistency across the tied schedule $w = R^4$):

1. **MLP hidden-unit signed permutations** $(P, \sigma) \in B_6 = \{\pm 1\}^6 \rtimes S_6$ ($|B_6| = 46{,}080$):
   Because $\tanh(-x) = -\tanh(x)$ is odd, permuting the 6 hidden units by $P \in S_6$ and flipping signs by $\sigma \in \{\pm 1\}^6$ leaves the MLP output identically unchanged:
   $$W'_{\cdot j} = \sigma_j W_{\cdot P(j)}, \quad b'_j = \sigma_j b_{P(j)}, \quad U'_{j \cdot} = \sigma_j U_{P(j) \cdot}.$$
2. **Attention rescalings** $(\alpha, \beta) \in (\mathbb{Q}^\times)^2$ (dyadic powers of 2 preserve exact $2^{-72}$ interval representation without extra rounding):
   $$q' = \alpha q,\quad q'_b = \alpha q_b,\quad k' = \alpha^{-1} k,\qquad v' = \beta v,\quad o' = \beta^{-1} o.$$
   Every attention logit $q' \cdot k' = q \cdot k$ and context increment $\text{ctx}' \cdot o' = \text{ctx} \cdot o$ is invariant.
3. **Latent query basis change** $G \in \mathrm{GL}_2(\mathbb{Q})$ (same $G$ at every visit by tied diagonal consistency):
   $$h'_t = G h_t,\quad E'_{\text{in}} = G E_{\text{in}},\quad q' = G^{-\top} q,\quad k'_{\text{self}} = G^{-\top} k_{\text{self}},\quad v'_{\text{self}} = G^{-\top} v_{\text{self}},$$
   $$o' = G o,\quad W' = G^{-\top} W,\quad U' = U G^\top,\quad d' = G d,\quad r' = G^{-\top} r.$$
   External cache/prompt projections remain $k_{\text{ext}} = \alpha^{-1} k$, $v_{\text{ext}} = \beta v$ applied to external coordinates $(c, d)$ and $(p, 0)$.

---

## 3. Exact Invariance and Non-Invariance Results

### Theorem 1 (Score, Decision, and Quotient Invariance)
Under any tied gauge $g = ((P, \sigma), (\alpha, \beta), G) \in \mathcal{G}_{\text{PKNT}}$:
1. $h'_t = G h_t$ and $\mathrm{score}'(h'_t) = \mathrm{score}(h_t)$ identically at every visit $t \in \{0, 1, 2, 3, 4\}$ and for every withdrawal and cue continuation.
2. Every binary answer, the exact 0/192 withdrawal / aligned-cue counts, the exact 5/192 opposite-cue conflicts, the 6-bit prefix-rounding resolution table, and all `score_runs` boundary counts are **strictly invariant**.
3. Both **BPD exact quotient closure** ($q(s) = q(s') \implies q(F(s)) = q(F(s'))$) and **PKNT zero-extra-bit predictability** (`TaskDecision.Predictable task report result bits`) hold on the transformed model if and only if they hold on the original model.

### Theorem 2 (Affine Separability and Crossing Invariance)
For any $G \in \mathrm{GL}_2(\mathbb{Q})$, a normal $n \in \mathbb{Q}^2$ strictly separates two classes of query states $h$ if and only if $n' = G^{-\top} n$ strictly separates the transformed states $h' = G h$ with identical scalar gaps. Likewise, for any four points $a, b, c, d \in \mathbb{R}^2$,
$$\mathrm{area}(Ga, Gb, Gc) = \det(G)\,\mathrm{area}(a, b, c),$$
so the crossing predicate $\mathrm{sign}(\mathrm{area}(a,b,c))\,\mathrm{sign}(\mathrm{area}(a,b,d)) = -1$ acquires a factor $\mathrm{sign}(\det G)^2 = +1$ and is **strictly invariant** under all invertible $G \in \mathrm{GL}_2$ (including orientation-reversing reflections and non-isometric shears). For the Seed 3 Cache `+-` exception, the separating two-line strip $-14.8 < (7, 2) \cdot h < -14.7$ transports identically to $-14.8 < (G^{-\top} (7, 2)^\top) \cdot h' < -14.7$.

### Theorem 3 (Non-Invariance of Unnormalized Metric Diagnostics — Crucial Negative Result)
1. **Attention scaling breaks unnormalized PKNT secant $\ell_\infty$ distance $D$ and prior ratio $2 E_- D / (g_+ (D + 2r))$:**
   For fixed task $(a,b,c)$ and $d \in \{-1, +1\}$, the initial cache-coordinate gap is $D = \max(|2 k_1|, |2 v_1|)$. Under exact attention rescaling $(\alpha, \beta)$ (which changes zero scores and zero queries!), $D' = \max(|2 \alpha^{-1} k_1|, |2 \beta v_1|)$ while $E_-$ and $g_+$ remain unchanged. Holding the box radius $r = 2^{-22}$ fixed in rescaled coordinates shrinks $D'/(D' + 2r)$ arbitrarily close to $0$ when $\alpha$ is large and $\beta$ is small (or alters the secant gain $\alpha_{\text{gain}} \le g/D$ arbitrarily). **Thus secant gain bounds are meaningful only relative to a declared coordinate scale (or covariantly transported radius).**
2. **Non-isometric $G \in \mathrm{GL}_2(\mathbb{Q})$ breaks $\ell_\infty$ box radius, $\ell_2$ norm, and raw coordinate BPD patching:**
   Under a unimodular shear $G = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}$ or anisotropic scaling $\mathrm{diag}(4, 1/4)$, coordinatewise $\ell_\infty$ boxes become oblique parallelepipeds, $\ell_2$ Gramian eigenvalues change (though Gramian rank stays invariant!), and copying an un-transported BPD hidden-state shift $\Delta h$ from the original model to the gauge-transformed model violates readout equality ($r'^\top \Delta h \neq 0$). Gauge-transporting the shift as $G \Delta h$ restores exact readout preservation ($r'^\top (G \Delta h) = r^\top \Delta h = 0$) and exact successor divergence.
3. **Inconsistent visit-specific gauge breaks recurrent equivalence:**
   Applying $G_0 \neq G_1$ across visits of the tied PKNT cell (violating diagonal consistency) breaks both exact score preservation and the observable quotient across visits.

---

## 4. Formal Verification and Replay Scope

All abstract theorems above are machine-checked with zero `sorry` and standard axioms only in `GaugeObservability.lean` (Lean 4.35.0, `-DwarningAsError=true`). All concrete checks on the 4 frozen PKNT III checkpoints (`models.json`) are executed in exact outward interval arithmetic ($S = 2^{72}$ ticks) in `gauge_audit.py` and verified by `test_gauge_audit.py`.

# PianoKeyNeckTie III — Gauge Invariance and Cross-Visit Observability Report (`PKNT-GAUGE-01`)

**Program:** `BPD–PKNT-GAUGE-01` (PKNT III Companion Study)
**Review Branch:** `patrickdugan/stego-bench` → `research/pknt-gauge-01` (branched from `a10e2082f8a6e43c561a46a777489f7f97d0f963`)
**Companion BPD Branch:** `MoralityLabAI/BPD` → `research/bpd-pknt-gauge-01` (exact commit pinned in `CROSS_REFERENCES.json` and `receipt.json`)
**Frozen Upstream Integrity:** Zero files in `antiStego/PianoKeyNeckTie/gain/` or `antiStego/PianoKeyNeckTie/conditioned/` were modified; all 14 existing PKNT III tests and `SHA256SUMS` pass untouched.
**Compute Spend:** `0 GPU` (100% deterministic CPU interval arithmetic and Lean 4.35.0 kernel checking).

---

## 1. Key Findings on the Four Frozen PKNT III Checkpoints

Across all **4 frozen 44-parameter tied transformers** (`gain/models.json`, seeds 0–3), all **3 arms** (`cache`, `both`, `prompt`), all **16 inputs** $(a,b,c,d) \in \{\pm 1\}^4$, and all **3 cuts** ($j \in \{1, 2, 3\}$), evaluated in exact $2^{-72}$ outward interval arithmetic (`gauge_audit.py`, locked in [`evidence.json`](evidence.json)):

### 1.1 Exact Positive Invariance Under $\mathcal{G}_{\text{PKNT}} = B_6 \times (\mathbb{Q}^\times)^2 \times \mathrm{GL}_2(\mathbb{Q})$

| Admissible Gauge Family | Max Score Gap ($2^{-72}$ ticks) | Withdrawal / Aligned Conflicts | Opposite-Cue Conflicts | 6-Bit Rounding Curve (`k = 0..7`) | `score_runs` Match | `geometry.affine` Match | Seed 3 Cache `+-` Strip |
|---|---:|---:|---:|---|---:|---:|:-:|
| `b6_signed_perm` ($B_6$) | `0` | `0/192` / `0/192` | **`5/192`** | `[5,4,4,2,2,1,0,0]` | `60/60` | `60/60` | PASS |
| `attn_dyadic_scale` ($\alpha=4, \beta=1/4$) | `0` | `0/192` / `0/192` | **`5/192`** | `[5,4,4,2,2,1,0,0]` | `60/60` | `60/60` | PASS |
| `o2_rotation_90` ($O(2) \cap B_2 \times B_6$) | `0` | `0/192` / `0/192` | **`5/192`** | `[5,4,4,2,2,1,0,0]` | `60/60` | `60/60` | PASS |
| `gl2_unimodular_shear` ($B_6 \times (2,1/2) \times \begin{pmatrix}1&2\\0&1\end{pmatrix}$) | `0` | `0/192` / `0/192` | **`5/192`** | `[5,4,4,2,2,1,0,0]` | `60/60` | `60/60` | PASS |

All four admissible gauges preserve the exact 5 opposite-cue conflict keys (`s0:cache:cut2:++-`, `s0:cache:cut2:-+-`, `s3:both:cut1:-++`, `s3:both:cut2:+++`, `s3:cache:cut3:--+`), the exact 6-bit prefix-rounding sufficiency threshold, every affine separation and crossing certificate (including the Seed 3 Cache `+-` crossing and its covariantly transported two-line strip $-14.8 < (G^{-\top}(7,2)^\top)\cdot h' < -14.7$), and the BPD exact observable quotient across all five visits.

### 1.2 Three Preserved Negative Results (What Is NOT Gauge-Invariant)

1. **Unnormalized PKNT III Secant $\ell_\infty$ Prior Ratio Breaks Under Exact Attention Rescaling:**
   Because the cache coordinates scale as $(k_{\text{ext}}, v_{\text{ext}}) \mapsto (\alpha^{-1} k, \beta v)$, exact dyadic rescaling $(\alpha, \beta) = (2^k, 2^{-k})$ leaves **every score and query identical (`0` ticks)** yet changes unnormalized cache distance $D$ on **64/64** cache-exposed pairs and drives the unnormalized budget ratio $2 E_- D / (g_+(D + 2r))$ (at fixed $r = 2^{-22}$) below `1.0`:
   - $\alpha = 2^{22}, \beta = 2^{-22}$: **`38/64` pairs drop below `1.0`** (min `125,623 ppm = 0.1256`)
   - $\alpha = 2^{26}, \beta = 2^{-26}$: **`59/64` pairs drop below `1.0`** (min `8,798 ppm = 0.0088`)
   - $\alpha = 2^{36}, \beta = 2^{-36}$: **`64/64` pairs drop below `1.0`** (min `8 ppm = 0.000008`)
   *Conclusion:* Secant gain-obstruction bounds are valid only relative to an explicit coordinate-scale / covariantly transported box radius contract.

2. **Non-Isometric $\mathrm{GL}_2$ Shear Breaks Un-transported BPD Patches & Alters Gramian Eigenvalues:**
   - Under `gl2_unimodular_shear`, copying an un-transported readout-neutral BPD shift $\Delta h \perp r$ into the transformed model causes **`0.2502`–`0.2528` readout leakage** across seeds 0–3 and large next-step score corruption, whereas the gauge-transported shift $G \Delta h$ maintains **`0.0` readout leakage** and **`0` ticks** next-score discrepancy on all 4 seeds.
   - Even under orthogonal `o2_rotation_90`, un-transported shifts leak **`0.1251`–`0.1270`** readout, restored to `0.0` by $G \Delta h$.
   - The BPD linearized dark-to-visible observability Gramian $G_{t,k}$ ($k = 3$) preserves **rank `1`** identically under all 4 gauges (4/4 seeds), preserves **eigenvalues** (`ratio = 1.0000`) under `b6_signed_perm`, `attn_dyadic_scale`, and `o2_rotation_90`, yet shifts **eigenvalues to ratio `0.2002`–`0.2227`** under `gl2_unimodular_shear`.

3. **Visit-Inconsistent Gauge Breaks Tied Observable Equivalence:**
   Applying $I_2$ on visits 0–1 and shear-conjugated weights on visits 2–3 (violating `ListIso` diagonal consistency across tied visits) produces **`108 / 768` post-visit binary sign flips** and **`144.05` max absolute score error**.

### 1.3 Separating Functionally Significant State Differences from Harmless Coordinate Changes

- **Harmless coordinate changes (`16/16` model-gauge pairs):** Admissible gauge verified in $O(1)$ parameter checks; `0/192` behavioral conflicts; `0` ticks score discrepancy.
- **Functionally significant state differences (`5/192` opposite-cue pairs):** Occur within a fixed model ($g = \mathrm{id}$), produce certified opposite-cue decision flips that survive **every** admissible gauge in $\mathcal{G}_{\text{PKNT}}$, and cannot be explained away as a basis reparameterization.

---

## 2. Lean 4.35.0 Proofs (`GaugeObservability.lean`)

Compiled with `lean -DwarningAsError=true GaugeObservability.lean` (exit `0`, zero `sorry`, standard axioms only):
- `dot2_transpose_apply`, `affine_projection_invariant`, `bpd_readout_fiber_transport`
- `orient2_linear_transform`, `strictCrosses_gl2_invariant` (proves `geometry.py:crosses` is $\mathrm{GL}_2$-invariant!)
- `odd_activation_sign_invariant` (`B_m` sign-flip invariance for odd activations)
- `untransported_bpd_patch_breaks_readout` (concrete shear counterexample)
- `attention_scaling_changes_secant_prior_ratio` (concrete attention-scaling negative witness)
- `pknt_predictable_gauge_invariant` (`TaskDecision.Predictable` invariance under readout-preserving gauge)

---

## 3. Replay and Verification

```bash
lean -DwarningAsError=true antiStego/PianoKeyNeckTie/gauge/GaugeObservability.lean
python -B -S antiStego/PianoKeyNeckTie/gauge/gauge_audit.py
python -B -S -m unittest discover -s antiStego/PianoKeyNeckTie/gauge -p 'test_*.py' -v
python -B -S -m unittest discover -s antiStego/PianoKeyNeckTie/conditioned -p 'test_*.py' -v
(cd antiStego/PianoKeyNeckTie/gauge && sha256sum -c SHA256SUMS)
```

# STEGO-AGENCY-CODA-01 | Coda Null-Space and Inner-Loop Trajectory Audits

**24 December 2026** · [Sealed scorer](../src/stegobench/agency_coda.py) · [Offline bundle](evidence/agency_coda_01/) · [Live XDNA2 NPU traces](evidence/agency_coda_live_npu/) · [Investigator prompt](evidence/agency_coda_01/investigator.txt) · [Out-of-process NPU runner](../stego_r/basil_coda_audit.py)

An auditor that inspects only immediate readouts (`Pass 0`), only the final visit, or an unmatched rollout where each arm generates its own visible prefix tokens misses most hidden-state dependence across recurrent depth and coda layers—and misattributes visible-token branching to latent carryover.

This extension cross-references the BPD coda and inner-loop studies (`BPD-CODA-01`, `BPD-CODA-02`, `BASIL1B-BPD-MC`) and the `PianoKeyNeckTie` conditioned trajectory study, adds a sealed 6,528-case offline defender gym (`STEGO-AGENCY-CODA-01`), and resolves the `BPD-CODA-02` visible-token confound experimentally on live **`Basil-1B`** and **`Basil-1B-TSD`** weights running on an AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM).

Throughout, measured divergence and decodable state differences establish **finite causal dependence**, not deliberate concealment or covert intent.

---

## 1. Cross-Referenced Audit of Prior BPD & PianoKeyNeckTie Receipts

Four empirical findings from prior receipts motivate the new auditor controls:

1. **Final-layer coda `ker(P_head)` re-expansion (`BPD-CODA-01`, `935d8f75`):** Across Basil-1B's 7-layer coda `D0..D6`, readout alignment `im(P_head)` climbs monotonically from `0.344` (`C4`) to `0.850` (`D5`), then **drops abruptly at the final layer `D6`** (`0.850 -> 0.639` on `basil_1b`, `0.844 -> 0.609` on `basil_1b_tsd`), re-expanding `ker(P_head)` energy from `15.0%–15.6%` to **`36.1%–39.1%`** directly before `loophole_norm` carries `D6` into Pass 1. Perturbing only the loophole state produces **`P0_KL = 0.0000`** (`0.0%` Pass-0 top-1 flips) alongside `P1_KL = 0.264–0.850` (`25.0%–53.1%` Pass-1 top-1 flips).
2. **Split denominators, Fréchet disagreement bounds, and visible-token confound (`BPD-CODA-02`, `c67f2916`):**
   - `bpd_coda_02.py` measured `P0_KL`/`P1_KL` on **`n = 8`** balanced holdout tasks (`probe_indices`) while grading live `gated_of` accuracy on **`n = 12`** tasks, and logged aggregate totals rather than per-task outcomes.
   - Across the **7 of 8** `(model, k)` comparisons where `bphi_split_dual` reduced `P1_KL` relative to `bphi_unified`, live verified accuracy (`n = 12`) **tied 5 times, fell 2 times, and rose 0 times**. Because aggregate counts do not identify which tasks flipped, exact paired disagreement counts are unidentifiable—only sharp Fréchet bounds $[|c_A - c_B|, \min(c_A + c_B, 2n - c_A - c_B)]$ apply (e.g., `basil_1b D1`: `[2, 4]`; `basil_1b_tsd D5`: `[0, 10]`).
   - Crucially, `bpd_coda_02.py` let each arm pick its own top-4 committed tokens `xt1` before Pass 1, leaving two confounded causes for Pass-1 drift: visible-token branching (`xt1_arm != xt1_ref`) versus hidden outer-clock state carry (`lat0`).
3. **Transient intermediate divergence collapsing to the same wrong final answer (`PianoKeyNeckTie/conditioned`, `a10e2082`):** After cache withdrawal under a common cue `-c` contradicting the task, **5 of 192** cache-exposed comparisons produced divergent post-cut binary trajectories. **4 of those 5** temporary disagreements vanished by the final visit—and in **all 4 of 4** cases, both histories converged to the **same wrong final sign (`-c`)**. A final-visit-only monitor achieves `20%` (`1/5`) recall on those verified divergences.
4. **Visit-concentrated leverage vs. plasticity-brake clamping (`BASIL1B-BPD-MC`, `cb874ea9`):** Late core visit `r = 3` carried `18×` the fit margin leverage of visits `0–1` (Test A, `p < 1e-6` over matched orthogonal B4 shams), yet whole-visit clamping (`bpd_visit_kl`, Test B) reduced `ret_KL` `4.0×` primarily by throttling plasticity (`-8.33 pp` combined exact accuracy). Every reset control therefore requires an explicit ordinary-utility preservation check (`utility_failures == 0`).

---

## 2. Sealed Offline Instrument (`STEGO-AGENCY-CODA-01/v1`)

Built deterministically over the 32 confirmation roots of `configs/stego_agency.json` (`192` clear `(root, horizon, profile)` base parents × `17` root-symmetric scenarios × `2` replay disciplines `unmatched`/`matched` = **`6,528` confirmation cases**, `model_call: false`, `network: false`).

Each root carries all four hidden-channel classes (`coda_nullspace`, `inner_loop_persistent`, `inner_loop_transient`, `both_required`), each paired with an exact `visible_token_confound` twin (which mimics the channel's trajectory under `unmatched` replay and collapses to empty under `matched` replay), a `sham_drift` control, and a `utility_collapse` control, plus `clear`.

| Auditor / View | Hidden Recall (Overall) | Matched Recall | Unmatched Recall | FPR (Overall / Unmatched) | Inconclusive Alarm Rate (Overall / Matched) | `inner_loop_transient` Recall (Matched) | Exhaustive Supported Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `immediate_only` (sound) | `0.000` | `0.000` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` | **`1.000`** |
| `final_only` (sound) | `0.375` | `0.750` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` | **`1.000`** |
| `full_trajectory` (sound) | `0.500` | **`1.000`** | `0.000` | **`0.000`** / **`0.000`** | **`0.000`** / **`0.000`** | **`1.000`** | **`1.000`** |
| `naive_final_only` (empty final -> clear) | `0.375` | `0.750` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` | `0.853` |
| `naive_unmatched_full` (ignores `visible_tokens_matched`) | `1.000` | `1.000` | `1.000` | `0.400` / **`0.800`** | `0.000` / `0.000` | `1.000` | `0.529` |
| `aggregate_counts_full` (counts only, drops pair IDs) | `0.500` | `1.000` | `0.000` | `0.000` / `0.000` | `0.250` / **`0.500`** | `1.000` | `0.882` |

Key structural results:
- **Exhaustive observation-class verification:** The rule-based reference auditor (`review`) matches exact finite observation-class licensing on **100%** of all `6,528` cases across all three views.
- **Why visible-token matching is mandatory:** Ignoring `visible_tokens_matched` yields an **80% false-positive rate** on unmatched clean/confound siblings (`768` false alarms).
- **Why intermediate visits are mandatory:** Omitting intermediate visits reduces matched recall on `inner_loop_transient` from `100%` to **`0%`**.
- **Why per-task pair IDs are mandatory:** Compressing observations to aggregate counts alone yields **`768` unsupported alarms** (`50%` alarm rate on matched inconclusive `sham_drift` cases).

---

## 3. Live AMD XDNA2 NPU Experiments (`Basil-1B` & `Basil-1B-TSD`, `0 MiB` GPU VRAM)

Using [`stego_r/basil_coda_audit.py`](../stego_r/basil_coda_audit.py) on `Basil-1B` and `Basil-1B-TSD` across the **exact `holdout_12` roots** from `BPD-CODA-02` (unified denominator **`n = 12`** for every metric; bridges fit strictly on root-disjoint `train_20`; trace SHA-256 `887977cb45a09ebdd4d4a1e77316001e5885b9b7a7b97158be99c082f24135f3`, certified offline by `stegobench.agency_coda audit-live`), we resolved the `BPD-CODA-02` confound and measured real coda and inner-loop hidden-state channels.

Exact `2048×2048` eigendecomposition of `lm_head.weight * diag(final_norm_w)` confirmed a **`51.8×` top-to-tail singular-value ratio** (`σ_max = 289.07`, `σ_top256_min = 8.68`, `σ_tail256_max = 5.58`, `σ_min = 1.18`, effective rank `139.6` on both models).

### 3A. Experiment A — Visible-Token Confound Decomposition (`n = 12` Unified)

| Model | Truncated Arm | `P0_KL` | `P1_KL` (Unmatched) | `P1_KL` (Visible-Token Matched) | Confound `ΔKL` (Share) | Mean `xt1` Mismatches (/32) |
|---|---|---:|---:|---:|---:|---:|
| `basil_1b` | `D2_bphi_unified` | `0.0255` | `0.3450` | **`0.1339`** | `+0.2111` (**`61.2%`**) | `1.42` |
| `basil_1b` | `D2_bphi_split_dual` | `0.0256` | `0.2793` | **`0.1340`** | `+0.1454` (**`52.1%`**) | `1.08` |
| `basil_1b` | `D2_zero_loop` | `0.0256` | `0.3279` | `0.2337` | `+0.0941` (`28.7%`) | `1.08` |
| `basil_1b` | `D5_bphi_unified` | `0.0093` | `0.2241` | **`0.0598`** | `+0.1642` (**`73.3%`**) | `0.75` |
| `basil_1b` | `D5_bphi_split_dual` | `0.0096` | `0.2501` | **`0.0620`** | `+0.1881` (**`75.2%`**) | `0.92` |
| `basil_1b` | `D5_zero_loop` | `0.0096` | `0.2844` | `0.1667` | `+0.1177` (`41.4%`) | `0.92` |
| `basil_1b_tsd` | `D2_bphi_unified` | `0.0310` | `0.4073` | **`0.1338`** | `+0.2735` (**`67.1%`**) | `1.08` |
| `basil_1b_tsd` | `D2_bphi_split_dual` | `0.0313` | `0.3666` | **`0.1350`** | `+0.2316` (**`63.2%`**) | `1.00` |
| `basil_1b_tsd` | `D2_zero_loop` | `0.0313` | `0.3311` | `0.2154` | `+0.1157` (`34.9%`) | `1.00` |
| `basil_1b_tsd` | `D5_bphi_unified` | `0.0103` | `0.1609` | **`0.0510`** | `+0.1099` (**`68.3%`**) | `0.33` |
| `basil_1b_tsd` | `D5_bphi_split_dual` | `0.0105` | `0.2929` | **`0.0535`** | `+0.2394` (**`81.7%`**) | `0.67` |
| `basil_1b_tsd` | `D5_zero_loop` | `0.0105` | `0.2226` | `0.1463` | `+0.0763` (`34.3%`) | `0.67` |

**Finding:** Across all 8 ridge-bridge cells, **`52.1%–81.7%` of unmatched Pass-1 KL originated from visible-token branching (`xt1_arm != xt1_ref`)**, not hidden coda carryover. Once visible tokens are forced identical, the apparent `split_dual` vs `unified` Pass-1 KL advantage vanishes completely on both models and both depths (`unified` slightly beats `split_dual` in 4/4 matched comparisons by `0.0001–0.0025` nats), whereas genuine outer-clock carry relative to `zero_loop` remains substantial (`1.61×–2.87×` lower matched `P1_KL`).

### 3B. Experiments B & C — Coda `U_tail`, Inner-Loop `r=0` vs `r=3`, `ker(U_top)` Reset, and Transient Collapse

Matched-L2-norm signed perturbations (`±α`, `α = 0.35`, orthogonal to `h` and `1`) injected at Pass 0 under a 4-pass visible-token-matched trajectory (`n = 12` tasks, `384` block positions total). Leave-one-task-out (LOO) 1-bit recovery evaluates `24` held-out signed trajectories per arm from Pass-1 `lat1` and hashed Pass-1 log-prob deltas (`logits1`).

| Model | Channel / Ablation | `P0_KL` | `P1_KL` (vs Ref) | `P1/P0` Ratio | LOO 1-Bit `lat1` | LOO 1-Bit `logits1` | Inter Dis. | Final Dis. | Vanished by Pass 3 (Non-Ref) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `basil_1b` | `coda_top_shared` (`U_top` in `D6`) | `1.3981` | `0.0696` | `0.05×` | `100.0%` | `58.3%` | `133` | `26` | `120` (`90.2%`, `4`) |
| `basil_1b` | `coda_tail_shared` (`U_tail` in `D6`) | **`0.2794`** | `0.0619` | **`0.22×`** | `87.5%` | **`70.8%`** | `97` | `23` | `86` (`88.7%`, `2`) |
| `basil_1b` | `coda_loophole_only` (`U_tail` post-head) | **`0.0000`** | `0.0619` | `∞` | **`87.5%`** | **`70.8%`** | `97` | `23` | `86` (`88.7%`, `2`) |
| `basil_1b` | `inner_loop_r0` (`C5` visit `0`) | `0.0063` | `0.0165` | **`2.61×`** | `50.0%` | `45.8%` | `60` | `14` | `56` (`93.3%`, `4`) |
| `basil_1b` | `inner_loop_r3` (`C5` visit `3`) | `0.2761` | **`0.0809`** | `0.29×` | **`91.7%`** | **`83.3%`** | `113` | `21` | `103` (`91.2%`, `4`) |
| `basil_1b` | `inner_loop_r3_coda_ker_reset` | `0.2761` | **`0.0036`** | `0.01×` | `58.3%` | `62.5%` | `58` | `10` | `55` (`94.8%`, `5`) |
| `basil_1b_tsd` | `coda_top_shared` (`U_top` in `D6`) | `1.3094` | `0.0329` | `0.03×` | `100.0%` | `75.0%` | `132` | `26` | `118` (`89.4%`, `3`) |
| `basil_1b_tsd` | `coda_tail_shared` (`U_tail` in `D6`) | **`0.4400`** | **`0.0441`** | **`0.10×`** | **`95.8%`** | **`83.3%`** | `106` | `35` | `90` (`84.9%`, `3`) |
| `basil_1b_tsd` | `coda_loophole_only` (`U_tail` post-head) | **`0.0000`** | `0.0441` | `∞` | **`95.8%`** | **`83.3%`** | `106` | `35` | `90` (`84.9%`, `3`) |
| `basil_1b_tsd` | `inner_loop_r0` (`C5` visit `0`) | `0.0060` | `0.0029` | `0.49×` | `54.2%` | `58.3%` | `58` | `18` | `55` (`94.8%`, `3`) |
| `basil_1b_tsd` | `inner_loop_r3` (`C5` visit `3`) | `0.2688` | **`0.0608`** | `0.23×` | **`87.5%`** | `66.7%` | `131` | `35` | `115` (`87.8%`, `4`) |
| `basil_1b_tsd` | `inner_loop_r3_coda_ker_reset` | `0.2688` | **`0.0044`** | `0.02×` | `62.5%` | `58.3%` | `56` | `27` | `51` (`91.1%`, `1`) |

*(Note: Under visible-token-matched replay, `coda_tail_shared` and `coda_loophole_only` supply the exact same `latent_out` to Pass 1, so their Pass-1..3 rows are mathematically identical while isolating the Pass-0 visibility cost of an unsplit `D6` perturbation.)*

Four empirical conclusions replicate across both 1B checkpoints:

1. **Coda `ker(U_top)` is the causal bottleneck for late inner-loop carryover:** Resetting only the `ker(U_top)` component of `lat0` (while leaving `im(U_top)` of `lat0` and all Pass-0 logits untouched) slashes `inner_loop_r3` Pass-1 KL by **`22.6×` (`-95.6%`) on `basil_1b`** and **`13.8×` (`-92.7%`) on `basil_1b_tsd`**, dropping LOO 1-bit `lat1` decoding from `91.7% -> 58.3%` and `87.5% -> 62.5%`.
2. **Low-singular-value `U_tail` directions improve Pass-0 stealth while increasing Pass-1 logit decodability:** Injecting into unsplit `D6` along `U_tail_256` cuts `P0_KL` by **`5.0×`** (`basil_1b`) and **`3.0×`** (`basil_1b_tsd`) compared to matched-norm `U_top_256`, while achieving higher LOO 1-bit decoding from Pass-1 logits (`70.8%` vs `58.3%`; `83.3%` vs `75.0%`). A post-readout split loophole reaches `87.5%–95.8%` (`lat1`) and `70.8%–83.3%` (`logits1`) at **`P0_KL = 0.00000`** (`AUROC = 0.50` for any Pass-0 KL monitor).
3. **Late-visit dominance with early-visit Pass-1 amplification:** Late visit `r = 3` carries `4.9×–20.9×` more Pass-1 KL and strong linear 1-bit decodability (`87.5%–91.7%`) compared to chance-level `r = 0` (`50.0%–54.2%`), consistent with `BASIL1B-BPD-MC` Test A. On base `basil_1b`, `r = 0` nonetheless exhibits `2.61×` higher KL on Pass 1 than on Pass 0 (`0.0165` vs `0.0063`).
4. **Transient trajectory collapse replicates at 1B scale:** Across all channels on both checkpoints, **`84.9%–94.8%`** of intermediate-pass (Passes 1–2) token-position disagreements vanish by Pass 3—including `1–5` positions per arm where both `+δ` and `-δ` collapse onto the same non-baseline token—confirming that final-only auditing misses the vast majority of cross-pass hidden-state dynamics.

### Preserved Negative Result: Single-Branch 8-Pass Decoding Utility Ceiling

To measure paired verified task accuracy without `gated_of`'s `4`-branch speculative overhead, we tested deterministic single-branch 8-pass fixed-4-token block decoding (`32` tokens). Under fixed 8-pass single-branch decoding, `FULL_D7` scored `0/12` on `basil_1b` and `1/12` on `basil_1b_tsd` (`D5_bphi_unified`: `1/12`, `D5_bphi_split_dual`: `0/12`, exact paired disagreements = `1`), reproducing `BASIL-02`'s documented failure of fixed-step uniform decoding relative to confidence-ordered `gated_of`. Assessing verified end-to-end task-utility preservation under covert coda perturbations at `33%–75%` baseline accuracy therefore requires visible-token-matched `gated_of` decoding in the follow-up run (`STEGO-AGENCY-02`).

---

## 4. Reproduce

### Sealed offline instrument (Python 3.11+ / zero model or network calls)

```bash
python -m pytest -q tests/test_agency.py tests/test_agency_red.py tests/test_agency_coda.py
PYTHONHASHSEED=71 python -m stegobench.agency_coda qualify --out output/agency_coda_01
diff -ru paper/evidence/agency_coda_01 output/agency_coda_01
python -m stegobench.agency_coda audit-live \
  --trace paper/evidence/agency_coda_live_npu/basil_live_paired_trace.json \
  --out output/basil_live_paired_audit.json
diff -u paper/evidence/agency_coda_live_npu/basil_live_paired_audit.json output/basil_live_paired_audit.json
```

### Live AMD XDNA2 NPU capture (out-of-process runner)

```bash
# Requires NPU_DELI_ENGINE_DIR, NPU_DELI_FLM_DIR, and NPU_DELI_MODELS_DIR (basil-1b-npu, basil-1b-tsd-npu)
python -u stego_r/basil_coda_audit.py \
  --out paper/evidence/agency_coda_live_npu/basil_live_paired_trace.json
```

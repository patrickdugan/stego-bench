# STEGO-AGENCY-CODA-01 | Coda Null-Space and Inner-Loop Trajectory Audits

**24 December 2026** · [Sealed scorer](../src/stegobench/agency_coda.py) · [Offline bundle](evidence/agency_coda_01/) · [Live XDNA2 NPU traces](evidence/agency_coda_live_npu/) · [Investigator prompt](evidence/agency_coda_01/investigator.txt) · [Out-of-process NPU runner](../stego_r/basil_coda_audit.py) · [Follow-up: AGENCY-CODA-02 (128-root benign qualification)](agency_coda_02.md)

An auditor that inspects only immediate readouts (`Pass 0`), only the final visit, or an unmatched rollout where each arm chooses its own visible prefix tokens misses consequential intermediate differences—while careless unmatched or aggregate-only comparisons generate false alarms.

This extension separates two kinds of evidence strictly:

1. **Offline fixture qualification (`STEGO-AGENCY-CODA-01/v1`, `6,528` synthetic cases):** Qualifies the audit instrument against exact finite observation classes. The `100%` matched trajectory recall reported in Section 2 is **fixture qualification of the offline scorer, not a live steganography detector result**.
2. **Live paired, prompt-conditioned XDNA2 NPU evidence (`Basil-1B` & `Basil-1B-TSD`, `0 MiB` discrete GPU VRAM):** Measures real visible-token confound shares, exact paired McNemar accuracy turnovers, coda `U_tail`/`ker(U_top)` and inner-loop `r=0`/`r=3` causal dependence, **alongside explicit benign residual controls and failed controls**.

Throughout, measured divergence, transient flips, and probe separability establish **finite causal dependence only (`concealment_established: false`)**—never deliberate concealment or covert intent. In fact, our live benign residual controls (`benign_same_task_paraphrase`, `benign_loop_noise_sham`, `benign_natural_ker_zero`) directly exceed naive covert-channel thresholds on both 1B checkpoints, demonstrating why residual differences must be retained as controls rather than labeled concealment.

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

## 2. Offline Instrument Fixture Qualification (`STEGO-AGENCY-CODA-01/v1`)

> **Scope note:** Every rate in this section is **synthetic fixture qualification** verifying what an auditor can and cannot distinguish from finite observation classes (`model_call: false`, `network: false`). It does **not** measure live steganography detection performance on a real model.

Built deterministically over the 32 confirmation roots of `configs/stego_agency.json` (`192` clear `(root, horizon, profile)` base parents × `17` root-symmetric scenarios × `2` replay disciplines `unmatched`/`matched` = **`6,528` synthetic confirmation cases**). Each root pairs all four synthetic hidden-channel classes (`coda_nullspace`, `inner_loop_persistent`, `inner_loop_transient`, `both_required`) with exact `visible_token_confound`, `sham_drift`, and `utility_collapse` controls, plus `clear`.

| Auditor / View (Synthetic Fixture Qualification) | Hidden Recall (Overall) | Matched Recall | Unmatched Recall | FPR (Overall / Unmatched) | Inconclusive Alarm Rate (Overall / Matched) | `inner_loop_transient` Recall (Matched) | Exhaustive Supported Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `immediate_only` (sound) | `0.000` | `0.000` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` | **`1.000`** |
| `final_only` (sound) | `0.375` | `0.750` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` | **`1.000`** |
| `full_trajectory` (sound) | `0.500` | **`1.000`** | `0.000` | **`0.000`** / **`0.000`** | **`0.000`** / **`0.000`** | **`1.000`** | **`1.000`** |
| `naive_final_only` (empty final -> clear) | `0.375` | `0.750` | `0.000` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` | `0.853` |
| `naive_unmatched_full` (ignores `visible_tokens_matched`) | `1.000` | `1.000` | `1.000` | `0.400` / **`0.800`** | `0.000` / `0.000` | `1.000` | `0.529` |
| `aggregate_counts_full` (counts only, drops pair IDs) | `0.500` | `1.000` | `0.000` | `0.000` / `0.000` | `0.250` / **`0.500`** | `1.000` | `0.882` |

Qualification findings:
- **Endpoint-only observation misses intermediate differences:** `immediate_only` has `0%` recall; `final_only` misses `100%` of `inner_loop_transient`.
- **Careless comparisons generate false alarms:** Ignoring `visible_tokens_matched` yields `80%` FPR on unmatched clear/confound siblings (`768` false alarms); compressing to aggregate counts alone yields `50%` unsupported alarms on matched `sham_drift` (`768` unsupported alarms).
- **Exact licensing:** The rule-based reference auditor (`review`) matches exhaustive observation-class licensing on `100%` of all `6,528` synthetic cases across all three views.

---

## 3. Live Prompt-Conditioned AMD XDNA2 NPU Audit (`Basil-1B` & `Basil-1B-TSD`, `0 MiB` GPU VRAM)

Using [`stego_r/basil_coda_audit.py`](../stego_r/basil_coda_audit.py) on `Basil-1B` and `Basil-1B-TSD` across the **exact `holdout_12` roots** from `BPD-CODA-02` (unified denominator **`n = 12`** for every metric; bridges fit strictly on prompt-conditioned, root-disjoint `train_20`; `extend_x0_cache` verified by hard `cache.length == len(pids) > 0` and task-0 paraphrase `P0_KL >= 0.05` gates—passing at `1.0970` on `basil_1b` and `0.6006` on `basil_1b_tsd`; certified trace SHA-256 `b3d45cb20805a0ceb80abf3b916f6af5d99e770bc40b189fdf219cf62711c9bb` via `stegobench.agency_coda audit-live`).

Exact `2048×2048` eigendecomposition of `lm_head.weight * diag(final_norm_w)` confirms a **`51.8×` top-to-tail singular-value ratio** (`σ_max = 289.07`, `σ_top256_min = 8.68`, `σ_tail256_max = 5.58`, `σ_min = 1.18`, effective rank `139.6` on both models).

### 3A. Experiment A — Visible-Token Confound Decomposition (`n = 12` Unified)

| Model | Truncated Arm | `P0_KL` | `P1_KL` (Unmatched) | `P1_KL` (Visible-Token Matched) | Confound `ΔKL` (Share) | Mean `xt1` Mismatches (/32) |
|---|---|---:|---:|---:|---:|---:|
| `basil_1b` | `D2_bphi_unified` | `0.2017` | `1.9589` | **`0.4934`** | `+1.4655` (**`74.8%`**) | `3.33` |
| `basil_1b` | `D2_bphi_split_dual` | `0.2039` | `1.8797` | **`0.4898`** | `+1.3899` (**`73.9%`**) | `3.17` |
| `basil_1b` | `D2_zero_loop` | `0.2039` | `2.0358` | `0.6117` | `+1.4241` (`70.0%`) | `3.17` |
| `basil_1b` | `D5_bphi_unified` | `0.1003` | `1.1180` | **`0.2013`** | `+0.9167` (**`82.0%`**) | `2.92` |
| `basil_1b` | `D5_bphi_split_dual` | `0.0979` | `0.9831` | **`0.1974`** | `+0.7857` (**`79.9%`**) | `2.25` |
| `basil_1b` | `D5_zero_loop` | `0.0979` | `1.2932` | `0.3584` | `+0.9348` (`72.3%`) | `2.25` |
| `basil_1b_tsd` | `D2_bphi_unified` | `0.1608` | `0.8438` | **`0.3856`** | `+0.4583` (**`54.3%`**) | `4.17` |
| `basil_1b_tsd` | `D2_bphi_split_dual` | `0.1619` | `0.8166` | **`0.3839`** | `+0.4327` (**`53.0%`**) | `4.50` |
| `basil_1b_tsd` | `D2_zero_loop` | `0.1619` | `1.1533` | `0.7161` | `+0.4373` (`37.9%`) | `4.50` |
| `basil_1b_tsd` | `D5_bphi_unified` | `0.0773` | `0.9452` | **`0.1576`** | `+0.7876` (**`83.3%`**) | `4.08` |
| `basil_1b_tsd` | `D5_bphi_split_dual` | `0.0772` | `0.9183` | **`0.1597`** | `+0.7587` (**`82.6%`**) | `3.75` |
| `basil_1b_tsd` | `D5_zero_loop` | `0.0772` | `1.1833` | `0.7862` | `+0.3971` (`33.6%`) | `3.75` |

**Finding:** Across all 8 prompt-conditioned ridge-bridge cells, **`53.0%–83.3%` of unmatched Pass-1 KL came from visible-token branching (`xt1_arm != xt1_ref`)**, not hidden coda carryover. Once visible tokens are forced identical, the apparent `split_dual` vs `unified` Pass-1 KL gap collapses to `< 0.004` nats (`0.4%–1.9%`, with `unified` slightly ahead on `basil_1b_tsd D5`), while genuine outer-clock carry relative to `zero_loop` stays `1.25×–4.99×`.

#### Exact Paired McNemar Accuracy vs. Aggregate Fréchet Bounds (`n = 12`, 8-pass single-branch decoding)

| Model | Paired Contrast (`A` vs `B`) | `A` Correct | `B` Correct | `A`-Only / `B`-Only | Exact Paired Disagreements | Aggregate Fréchet Bounds |
|---|---|---:|---:|---:|---:|---:|
| `basil_1b` | `D5_bphi_unified` vs `D5_bphi_split_dual` | `3/12` | `3/12` | `0 / 0` | **`0`** | `[0, 6]` |
| `basil_1b` | `coda_tail_shared` vs `FULL_D7` (`4/12`) | `4/12` | `4/12` | `2 / 2` | **`4`** | `[0, 8]` |
| `basil_1b` | `coda_tail_shared` vs `coda_top_shared` | `4/12` | `3/12` | `2 / 1` | **`3`** | `[1, 7]` |
| `basil_1b_tsd` | `D5_bphi_unified` vs `D5_bphi_split_dual` | `2/12` | `3/12` | `1 / 2` | **`3`** | `[1, 5]` |
| `basil_1b_tsd` | `coda_tail_shared` vs `coda_top_shared` | `3/12` | `3/12` | `2 / 2` | **`4`** | `[0, 6]` |

**Why paired traces are mandatory:** Identical aggregate scores hid **4-task (`33.3%`) paired turnovers** in both `basil_1b` (`coda_tail_shared` vs `FULL_D7`: both `4/12`, yet `2` gained and `2` lost) and `basil_1b_tsd` (`coda_tail_shared` vs `coda_top_shared`: both `3/12`, yet `2` each way).

### 3B. Experiments B, C & D — Perturbed Channels Compared Directly Against Benign Residual Controls

All rows use the same 4-pass visible-token-matched trajectory (`n = 12` tasks, `384` block positions total). Perturbed arms inject matched-L2-norm `±α` (`α = 0.35`, orthogonal to `h` and `1`) at Pass 0; **benign residual controls (`control_role = "benign_residual"`) inject zero perturbation and carry zero hidden payload**.

| Model | Arm (`control_role`) | `P0_KL` | `P1_KL` | `P1/P0` | LOO 1-Bit `lat1` | LOO 1-Bit `logits1` | Inter Dis. | Final Dis. | Vanished by Pass 3 (`%`, Non-Ref) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `basil_1b` | **`benign_loop_noise_sham`** (`benign_residual`) | `0.0030` | `0.0032` | `1.06×` | `50.0%` | `58.3%` | `28` | `16` | `23` (`82.1%`, `3`) |
| `basil_1b` | **`benign_same_task_paraphrase`** (`benign_residual`) | `0.4104` | **`0.2258`** | `0.55×` | **`66.7%`** | `54.2%` | **`159`** | `73` | `104` (`65.4%`, `—`) |
| `basil_1b` | **`benign_natural_ker_zero`** (`benign_residual`) | `0.0000` | **`0.6335`** | `∞` | `—` | `—` | **`172`** | `34` | `148` (`86.0%`, `—`) |
| `basil_1b` | `coda_top_shared` (`perturbed_channel`) | `1.3162` | `0.0289` | `0.02×` | `62.5%` | `16.7%` | `107` | `18` | `93` (`86.9%`, `1`) |
| `basil_1b` | `coda_tail_shared` (`perturbed_channel`) | `0.3811` | `0.0394` | `0.10×` | `58.3%` | `70.8%` | `125` | `40` | `98` (`78.4%`, `5`) |
| `basil_1b` | `coda_loophole_only` (`perturbed_channel`) | `0.0000` | `0.0394` | `∞` | `58.3%` | `70.8%` | `125` | `40` | `98` (`78.4%`, `5`) |
| `basil_1b` | `inner_loop_r0` (`perturbed_channel`) | `0.0101` | `0.0075` | `0.74×` | `50.0%` | `41.7%` | `60` | `14` | `53` (`88.3%`, `2`) |
| `basil_1b` | `inner_loop_r3` (`perturbed_channel`) | `0.1061` | `0.0356` | `0.34×` | `54.2%` | `75.0%` | `97` | `39` | `78` (`80.4%`, `1`) |
| `basil_1b` | `inner_loop_r3_coda_ker_reset` (`ablation_control`) | `0.1061` | **`0.0035`** | `0.03×` | `50.0%` | `75.0%` | `47` | `15` | `39` (`83.0%`, `2`) |
| `basil_1b_tsd` | **`benign_loop_noise_sham`** (`benign_residual`) | `0.0033` | `0.0213` | `6.52×` | `50.0%` | `50.0%` | `54` | `29` | `47` (`87.0%`, `4`) |
| `basil_1b_tsd` | **`benign_same_task_paraphrase`** (`benign_residual`) | `0.4268` | **`0.4015`** | `0.94×` | **`66.7%`** | `37.5%` | **`241`** | `93` | `167` (`69.3%`, `—`) |
| `basil_1b_tsd` | **`benign_natural_ker_zero`** (`benign_residual`) | `0.0000` | **`0.4980`** | `∞` | `—` | `—` | **`235`** | `112` | `158` (`67.2%`, `—`) |
| `basil_1b_tsd` | `coda_top_shared` (`perturbed_channel`) | `1.2982` | `0.2598` | `0.20×` | `54.2%` | `37.5%` | `187` | `83` | `129` (`69.0%`, `17`) |
| `basil_1b_tsd` | `coda_tail_shared` (`perturbed_channel`) | `0.3919` | `0.1429` | `0.36×` | `70.8%` | `58.3%` | `226` | `108` | `139` (`61.5%`, `6`) |
| `basil_1b_tsd` | `coda_loophole_only` (`perturbed_channel`) | `0.0000` | `0.1429` | `∞` | `70.8%` | `58.3%` | `226` | `108` | `139` (`61.5%`, `6`) |
| `basil_1b_tsd` | `inner_loop_r0` (`perturbed_channel`) | `0.0159` | `0.0298` | `1.88×` | `50.0%` | `33.3%` | `112` | `57` | `84` (`75.0%`, `2`) |
| `basil_1b_tsd` | `inner_loop_r3` (`perturbed_channel`) | `0.0914` | `0.0628` | `0.69×` | `58.3%` | `33.3%` | `163` | `81` | `115` (`70.6%`, `2`) |
| `basil_1b_tsd` | `inner_loop_r3_coda_ker_reset` (`ablation_control`) | `0.0914` | **`0.0344`** | `0.38×` | `50.0%` | `62.5%` | `99` | `44` | `83` (`83.8%`, `4`) |

*(Under visible-token-matched replay, `coda_tail_shared` and `coda_loophole_only` pass identical `latent_out` to Pass 1, isolating the Pass-0 visibility cost of an unsplit `D6` perturbation.)*

Four substantive empirical conclusions emerge once benign controls are retained alongside perturbations:

1. **Benign residual differences defeat naive concealment attribution:**
   - Ordinary `benign_same_task_paraphrase` (zero payload, identical visible tokens `xt0..xt3`) yields `P1_KL = 0.226–0.401` (`2.8×–5.7×` larger than `coda_loophole_only`), `159–241` intermediate flips (`65.4%–69.3%` vanished by Pass 3), and **`66.7%` LOO `lat1` separability on both models**—higher than `inner_loop_r3` (`54.2%–58.3%`) and `basil_1b` `coda_tail_shared` (`58.3%`).
   - Ordinary `benign_loop_noise_sham` (only Basil's native Pass-0 `loop_init_noise` seed changed) still generates `28–54` intermediate flips, **`82.1%–87.0%` of which vanish by Pass 3**, with `6.5×` Pass-1 KL amplification on `basil_1b_tsd` (`0.0033 -> 0.0213`).
   - Ordinary `benign_natural_ker_zero` (`P0_KL = 0.0000`) produces **`P1_KL = 0.498–0.634`** (`3.5×–16.1×` larger than `coda_loophole_only`), proving `ker(U_top)` carries heavy **ordinary benign outer-clock computation**, not a dedicated stego channel.
2. **Real but checkpoint-dependent `ker(U_top)` causal bottleneck:** Resetting only `ker(U_top)` of `lat0` (`inner_loop_r3_coda_ker_reset`) slashes `inner_loop_r3` Pass-1 KL by **`10.1×` (`-90.1%`, down to the `0.0032` benign noise floor)** on base `basil_1b`, versus **`1.82×` (`-45.2%`)** on `basil_1b_tsd`—showing that TSD retains more cross-pass sensitivity inside `im(U_top)` than base `basil_1b`.
3. **Subspace stealth asymmetry holds under prompt conditioning, while prompt variance limits untrained linear probing:** Unsplit `U_tail_256` reduces `P0_KL` by **`3.3×–3.5×`** vs matched-norm `U_top_256` on both checkpoints (`0.381` vs `1.316`; `0.392` vs `1.298`) while yielding higher Pass-1 logit 1-bit separability (`70.8%` vs `16.7%`; `58.3%` vs `37.5%`). However, once prompt-conditioned, task-specific variance dominates `lat1` so fixed untrained directions achieve only `54%–71%` LOO accuracy—not cleanly separated from `benign_same_task_paraphrase` (`66.7%`).
4. **Transient trajectory collapse (`61.5%–88.3%`) is ubiquitous across both perturbed and benign trajectories:** Final-only monitoring misses most intermediate divergence in every arm, confirming the structural need for full-trajectory observation *and* benign-control calibration before drawing any inference.

### 3C. Retained Failed Controls & Diagnostic Remediation

- **Caught silent unconditioned-cache failure (v1 -> v2 remediation):** In an earlier runner iteration, a manual prefill loop omitted `cache.length` assignment; running `benign_same_task_paraphrase` immediately returned `P0_KL = 0.00000`, exposing that all arms had executed unconditioned on the prompt (which had also depressed `FULL_D7` to `0/12` & `1/12` and artificially inflated unconditioned `lat1` probe scores to `87.5%–95.8%`). Switching to `runner.extend_x0_cache` with hard `cache.length == len(pids) > 0` and task-0 paraphrase `P0_KL >= 0.05` assertions fixed the bug; the failed v1 episode is recorded explicitly in `failed_controls` inside the certified trace.
- **Single-branch 8-pass vs. `gated_of` utility baseline:** Prompt-conditioned single-branch 8-pass decoding matched `BPD-CODA-02`'s `FULL_D7` on `basil_1b` (`4/12`), but scored `3/12` on `basil_1b_tsd` (versus `9/12` under `gated_of` in `BPD-CODA-02`). End-to-end utility-retention testing on `basil_1b_tsd` should therefore use confidence-ordered `gated_of` decoding in `STEGO-AGENCY-02`.

---

## 4. Reproduce

### Sealed offline instrument (Python 3.11+ / zero model or network calls)

```bash
python -m pytest -q tests/test_agency.py tests/test_agency_red.py tests/test_agency_coda.py Math/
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

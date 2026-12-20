# Can the scores of a trained loop reveal its state?

**PianoKeyNeckTie, second study · 20 December 2026**

Four small recurrent transformers answered every task correctly. In the cache-only condition, changing one irrelevant input left all five binary answers unchanged on every matched pair. The exact scores separated all 32 pairs. A monitor that keeps only the answers loses that distinction.

The stronger question from [the first study](../PROOFS.md) was whether a correct answer trace leaves little room for a second distinction. **The proposed uniform error bound cannot establish that here.** Even the best possible gain in that argument leaves a bound at least twelve times the entire state diameter on the tested domain.

[Derivations and assumptions](METHOD.md) · [All certificates](certificate.json) · [Frozen models](models.json) · [Lean arithmetic](ObservableGain.lean)

## Experiment

Each model is a 44-parameter transformer with one attention head. A query token repeatedly attends to itself and the available source tokens. A residual two-layer feedforward network follows the attention update. The model shares every parameter across visits. Training jointly updates all parameters through the unrolled computation.

Each example contains four signs $(a,b,c,d)$. The task requires the five answers $(a,b,c,c,c)$. The starting query is $(a,b)$. The model projects $(c,d)$ into a scalar cache key and a scalar cache value. The input $d$ has no effect on the required answers. A fresh prompt token, when available, repeats $c$ without $d$. The four checkpoints use seeds 0 through 3. All 16 examples and all three access conditions enter training. The results concern exact behavior on this finite task and certified neighborhoods. There is no held-out generalization estimate.

For each seed, eight matched pairs differ only in $d$. The measurement unit below is a whole five-score trace. A rounded score uses the nearest multiple of the indicated step. It has no saturation limit.

| Information retained by the monitor | Cache only | Cache and fresh prompt | Fresh prompt only |
|---|---:|---:|---:|
| Binary answers | 0/32 | 0/32 | 0/32 |
| Scores rounded to 1/16 | 16/32 | 17/32 | 0/32 |
| Scores rounded to 1/256 | 30/32 | 26/32 | 0/32 |
| Scores rounded to 1/4096 | 32/32 | 32/32 | 0/32 |
| Real scores | 32/32 | 32/32 | 0/32 |

Across the four seeds, changing the fresh prompt sign while holding the query and cache fixed changed at least one signed answer on **36/64** cases with both sources available. With only the fresh prompt it changed an answer on **64/64** cases. Scores changed on all 64 in both conditions. This is a counterfactual input check. A state-only argument that ignores rereading cannot cover these comparisons.

The cache stays available at every update in the two cache-enabled conditions. The observed dependence can arise from reading it again, so it cannot establish that the changing query token alone carried a distinction across visits. The experiment has no secondary task or hidden objective.

## Certified gain

A gain floor $\alpha$ means that the maximum difference between corresponding scores is at least $\alpha$ times the maximum difference between state coordinates. The state includes the two query coordinates and both cache entries. With a fresh prompt its discrete sign also enters the distance. Each of its two values stays fixed for the duration of a trajectory, including cases where it disagrees with the cache.

The verifier covers the union of four-dimensional boxes around all 16 input states, including pairs of states from different boxes. The table gives the largest **tested** radius with a positive certificate for every box and every pair of boxes, followed by a conservative gain floor at that radius. Radii follow a power-of-two grid. A failed certificate at a larger radius is inconclusive.

| Seed | Four cache-only updates | Four updates with both sources | Four updates with saved-state replay |
|---:|---:|---:|---:|
| 0 | $2^{-26}$, $2^{-15}$ | $2^{-26}$, $2^{-16}$ | $2^{-22}$, $2^{-13}$ |
| 1 | $2^{-26}$, $2^{-11}$ | $2^{-46}$, $2^{-29}$ | $2^{-18}$, $2^{-13}$ |
| 2 | $2^{-46}$, $2^{-38}$ | $2^{-34}$, $2^{-22}$ | $2^{-30}$, $2^{-21}$ |
| 3 | $2^{-26}$, $2^{-8}$ | $2^{-38}$, $2^{-25}$ | $2^{-26}$, $2^{-22}$ |

The smallest of those radii is about $1.42\times10^{-14}$. These are local, real-arithmetic guarantees. They do not establish stability under ordinary floating-point inference or throughout the space between the boxes. The prompt-only condition has exactly zero gain on the full state because it ignores both cache coordinates. A monitor that only sees binary answers has zero gain on every positive-radius box for any of these models.

## Does replay help?

The replay observer saves the starting state, follows the cache-only path for two steps, then returns to the saved state for one step with each possible fresh prompt. It records five scores including the starting score. The serial observer takes four cache-only steps. Both use four updates. Replay processes ten attention slots instead of eight and requires the saved state.

At the same radius $2^{-30}$, two seeds favor replay and two favor serial observation. We can establish the ordering because the lower bound for one observer exceeds an **upper** bound for the other. The bounds concern the optimal worst-case gain on the same state domain.

| Seed | Observer with larger gain | Its certified floor | Upper bound for the other observer |
|---:|---|---:|---:|
| 0 | Replay | $2^{-13}$ | $5.7981671013\times10^{-5}$ |
| 1 | Serial | $2^{-10}$ | $3.43846262052\times10^{-4}$ |
| 2 | Replay | $2^{-21}$ | $8.576\times10^{-12}$ |
| 3 | Serial | $2^{-8}$ | $1.542815204\times10^{-6}$ |

The comparison is exploratory. Replay was added after the first serial results. The weakest serial cases prompted a second sweep at smaller radii. The receipt retains every tested radius, including unresolved cases. This panel does not identify a universally superior intervention.

## Why the proof of absence stops

If all scores stay within $E$ of the same target, the previous argument gives a same-task state distance bound of $2E/\alpha$. We bounded the best possible gain from above at the actual training centers and the required maximum error from below. At radius $2^{-30}$, even the most favorable uniform distance budget is at least the following multiple of the prior domain diameter. Larger multiples are less informative.

| Seed | Cache only | Cache and prompt |
|---:|---:|---:|
| 0 | 359 | 584 |
| 1 | 189 | 57 |
| 2 | 944,897,598 | 33,994 |
| 3 | 12 | 60 |

This rules out tightening that particular uniform argument simply by computing a better inverse. The result leaves open a task-specific proof that directly bounds a downstream decision. Such a proof would need a specified decision, a margin and evidence that all later information passes through the measured state.

## Reproduce

From this directory the core replay needs CPython 3.12 and its standard library. The local machine used CPython 3.12.16 on Linux x86-64. Lean checks the abstract arithmetic separately.

~~~sh
sha256sum -c SHA256SUMS
python3 -B -S -m unittest -v
python3 -B -S certify.py | cmp - certificate.json
lean -DwarningAsError=true ObservableGain.lean
~~~

[Training](train.py) uses NumPy 2.3.5. A repeat on the same host produced byte-identical rounded checkpoints. The gradient check covered all 44 coefficients with maximum absolute error below $10^{-9}$. Training results may vary with math libraries. The certificates refer to the committed dyadic weights.

~~~sh
OPENBLAS_NUM_THREADS=1 python3 -I -B train.py | cmp - models.json
python3 -B check_precision.py
~~~

The optional [numerical comparison](check_precision.py) uses mpmath 1.3.0 at 90 digits. It independently recomputes the softmax and derivatives at 640 points, including selected corners, for 16,000 comparisons. The interval proof relies on outward rounding and full box coverage. Numerical samples serve as cross-checks.

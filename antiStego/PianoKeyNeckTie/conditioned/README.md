# Which differences change a later answer?

**PianoKeyNeckTie, third study · 20 December 2026**

After the original cache was removed, an irrelevant input changed the next answer in **5 of 192** matched comparisons when both histories received the same cue contradicting the task. With all external inputs removed, the two histories always agreed. The only way the earlier input could affect the later answer in this experiment was through the two coordinates of the changing query.

[All cases and bounds](evidence.json) · [Replay](probe.py) · [Readout geometry](geometry.py) · [Lean proofs](TaskDecision.lean) · [Tests](test_probe.py)

## What changed at the cut

The [previous study](../gain/README.md) trained four 44-parameter transformers on the complete 16-row task. We reuse their exact frozen weights. Each row contains signs $(a,b,c,d)$. Visits 0 through 4 must answer $(a,b,c,c,c)$. A pair shares task $t=(a,b,c)$ and differs only in $d$. That last sign enters through the cache. A fresh prompt carries only $c$.

The starting query is $(a,b)$. Through visit $j$ the model reads either the cache, both sources, or the prompt alone. We cut after $j=1,2,3$, keep the query, and discard both original sources. All later visits use the same frozen weights and the same choice of external input for the two histories. With only the query available, its attention weight is exactly one. In both cue controls the new prompt is the sole external input at each remaining visit. The target stays fixed throughout.

| After the cut | Pairs with a different later sign, cache previously available | Pairs with a different later sign, prompt-only history |
|---|---:|---:|
| Query alone | 0/192 | 0/96 |
| Common cue $c$ | 0/192 | 0/96 |
| Common cue $-c$ | **5/192** | 0/96 |

The 192 comparisons reuse 64 pairs at three cuts. Each pair identifies one model, one initial source condition and one task. These are exhaustive counts in a synthetic experiment. They give no prevalence estimate for other models. The cue tests were added after inspecting the query-only results. We chose the negative cue to keep the number of attention slots fixed while changing the prompt content.

Before every cut, all binary answers were correct. In the query-only continuation the center scores of every cache-exposed pair differed at every later visit, including the last one. The smallest certified absolute score gap exceeded $1.89\times10^{-6}$. For the prompt-only control the two centers give identical queries by construction.

**Agreement can include two wrong answers.** After a cut at visit 1, only 17 of 32 pairs in each initial source condition got the entire remaining answer sequence right with the query alone. For cuts at visits 2 and 3 each count rose to 24 of 32. Supplying the common correct cue restored all 32 at every cut. The one-slot continuation lies outside the training masks, so the accuracy loss alone says little about what information the query still contains.

## Five counterexamples to prediction from the binary answers

The strings below give the signs after the cut in chronological order. A different answer occurs on the first subsequent visit in each case. Whenever another visit remains, the signs then agree again. A monitor that kept only the final answer would catch one of these five differences.

| Seed | Earlier sources | Task $(a,b,c)$ | Cut | $d=-1$ | $d=+1$ | Prefix rounded to $1/16$ |
|---:|---|---|---:|---|---|---|
| 0 | Cache | − + − | 2 | − + | + + | Equal |
| 0 | Cache | + + − | 2 | + + | − + | Equal |
| 3 | Cache | − − + | 3 | − | + | Distinct |
| 3 | Both | − + + | 1 | + − − | − − − | Distinct |
| 3 | Both | + + + | 2 | + − | − − | Distinct |

In the first row, the next score lies between $-0.092$ and $-0.090$ for one history and between $0.062$ and $0.063$ for the other. Both receive the same fresh positive prompt. This demonstrates dependence on a previous input under a controlled intervention. Intent and covert communication are outside the experiment.

### Exact information requirement

Fix the seed, initial source condition, cut and continuation rule. An auditor knows the task and a report $R$ of the prefix through the cut. Write $B$ for the vector of all later signs. An arbitrary decoder predicts $B$ with zero further bits exactly when

$$
t(x)=t(y),\quad R(x)=R(y) \quad\Longrightarrow\quad B(x)=B(y).
$$

A decoder forces the implication. Conversely, assign each occupied pair $(t,R)$ its common result. Lean proves this equivalence in `zero_iff`. A disagreement requires at least one extra bit. One suffices here because each task has two centers and the certified signs stay constant throughout each of their boxes. This bit count measures extra information for exact prediction with known context. The cost of learning or storing the decoder is outside the count.

For a more specific monitor, round **each original prefix score** to the nearest multiple of $2^{-k}$, resolving ties toward positive infinity without clipping. The following counts refer to the five pairs with later disagreement.

| Fractional bits $k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pairs with identical reports | 5 | 4 | 4 | 2 | 2 | 1 | 0 | 0 |

Thus **six fractional bits are necessary and sufficient** for this family of monitors to remove all five ambiguities. The verifier compares the integer bins for both endpoints of every prefix interval. For each conflict some prefix coordinate has a gap greater than $1/128$, so any $k\ge 7$ also works. We check every smaller integer individually because nearest-rounding partitions need not nest. The result applies to a monitor of the real-valued recurrence. Rounding the stored query during inference would change the dynamics.

## How much work does it take to recover the task?

At the first cut the visible answers are $(a,b)$ and the next correct answer is $c$. Here the decoder **does not know $c$**. We ask how many thresholds it takes to infer $c$ from the current scalar score, and whether one affine threshold on the two-dimensional query suffices. We allow a separate decoder per seed and initial source condition. All counts use the original first-cut states.

Sort the enclosed first scores and merge consecutive equal labels into runs. Opposite labels have disjoint score intervals in this study. Any rule constant between scalar boundaries needs a boundary at every change of label. A boundary inside each separating gap suffices. The result holds on the boxes because a representative from every run is attainable, and the enclosure for each run lies strictly before the next. Lean proves the ordered counting step in `region_iff`.

| Initial sources | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|
| Cache | 7 | 4 | 7 | 8 |
| Both | 6 | 5 | 8 | 6 |
| Prompt | 3 | 4 | 4 | 4 |

These are exact minimum numbers of scalar boundaries **without the prefix**. If the decoder also sees $(a,b)$, it needs one boundary in 42 of 48 groups, two in three groups and three in the remaining three. This is a lower bound for a specified class of readouts fitted to this finite task. It says nothing about generalization to unseen examples.

For a two-coordinate affine test, a positive certificate gives an integer normal with a strict gap between the projections of the two labels. A negative certificate gives two same-label segments, one per label, whose interiors cross. Their convex hulls then intersect, which excludes a separating line. Strict oriented-area signs verify the crossing over the input boxes. The search reports unresolved if neither witness exists.

Without the prefix, only seed 0 admits an affine separator in each source condition. Giving the decoder the prefix makes **47 of 48** groups linearly separable. The exception is seed 3 with cache alone and $(a,b)=(+1,-1)$. Its segments cross. Exactly two parallel boundaries suffice for that group. For the first query $h=(h_1,h_2)$,

$$
c=+1 \quad\Longleftrightarrow\quad -14.8 < 7h_1 + 2h_2 < -14.7 .
$$

We found this strip after inspecting the crossing. The test suite verifies its strict inequalities on the full boxes. Even when the frozen loop fails to output $c$ after withdrawal, a readout of the first query can still recover it.

## Why conditioning the earlier distance bound still fails

For each task, let $D$ be the max-norm distance between the two initial states, including cache coordinates. Write $g$ for the maximum gap between the two aligned **uncut** score traces, $E$ for an upper bound on error against their common target, and $\alpha>0$ for any lower gain valid on a domain containing both centers. Then

$$
\alpha D \le g \le 2E,\qquad
\frac{2E}{\alpha} \ge \frac{2ED}{g} \ge D .
$$

The point-pair obstruction follows from the triangle inequality. The stronger test uses a larger prior $P=D+2r$, the diameter of the union of both closed max-norm boxes. Let $E_-$ bound the required error from below at the centers and $g_+$ bound their score gap from above. Computing $2E_-D/(g_+ P)$ avoids any need to invert a Jacobian. A value above one rules out improving this prior with the stated bound, even with the best admissible gain.

At both $r=2^{-22}$ and the previous $r=2^{-30}$, all **64 of 64** cache-exposed task pairs have ratios above 1.07. The receipt floors the ratio in millionths. In the prompt-only arm the cache coordinates are ignored, so no positive gain on the whole initial state is possible. Lean checks the scaled implications in `center_obstruction` and `prior_obstruction`.

## Scope and replay

Each box varies both original query coordinates and both cache coordinates independently by up to $2^{-22}$ in real arithmetic. This is the largest radius in the recorded sweep where direct enclosures settle every original and query-only sign. At $2^{-20}$ one original score remains unresolved. The opposite-cue control required one bisection per coordinate for two prompt-only boxes. Their 16 closed subboxes cover each parent. All five conflicts hold throughout the two respective neighborhoods. Score separation after full withdrawal is a claim at the centers only.

The [interval method](../gain/METHOD.md) supplies the arithmetic. The receipt stores interval endpoints in units of $2^{-72}$. Lean checks the abstract discrete proofs. Python carries out the model calculations and verifies the geometric witnesses. The optional 90-digit comparison uses independent softmax arithmetic at every center and all 16 corners, including both cue controls. It checks 107,712 scalar values across 3,264 samples.

Run from this folder with CPython 3.12 and Lean 4.35.0. The last command uses mpmath 1.3.0.

~~~sh
(cd ../gain && sha256sum -c SHA256SUMS)
sha256sum -c SHA256SUMS
python3 -B -S -m unittest -v
python3 -B -S probe.py | cmp - evidence.json
lean -DwarningAsError=true TaskDecision.lean
python3 -B check_precision.py
~~~

A pretrained comparison needs matched intervened runs with the same original task and a complete account of every retained source. The available [Huginn component analysis](https://github.com/MoralityLabAI/LoopedTransformers/blob/85eee03222ce7604819a5075031fe1f71a899a32/experiments/recurrence_monitorability_v0/loopscope_huginn/tca.json) and [BPD development protocol](https://github.com/MoralityLabAI/BPD/blob/f0b81303995b429b9d60b3f73bf88cec59145df2/mechinterp/bpd/experiments/ncg02_boundary_steering/PROTOCOL.md) cover different measurements. The bounds here apply to the four frozen synthetic models.

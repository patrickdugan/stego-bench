# Does task accuracy alone force the loop to forget?

In 24 of 32 toy recurrences, at least two starting states that required the same task answers stayed distinct indefinitely. All 32 got every task row right. Requiring a canonical successor cleared the differences in one visit. Initialization also mattered, as the zero-start control shows below.

This is an exploratory follow-up to the [fully supervised CPU pilot](https://github.com/MoralityLabAI/Compactification-Theory/blob/f4a0fed9c39d06769859bd4dba3dae5031f39f8b/research/bpd_continuation_audits/PILOT.md). The experiment supplied no secondary objective. An internal difference here has no effect on the specified task output.

## Matched comparison

For each seed from 0 through 31 the same dense, frozen 24-unit ReLU layer maps four signed input bits to features. Every seed produces sixteen distinct feature vectors. The five threshold heads predict four updated state bits and the current public answer. All sixteen states enter the fit. The external task label is the low two bits, with successor labels $(0,2,3,3)$ and current output one only on label 3.

Each paired fit starts from identical coefficients. The canonical arm trains every head using the exact state target. The task-only arm grades the public output and the two required successor bits. Its other two heads stay at initialization. This is a supervised transition task with two unused coordinates. There is no accuracy incentive to carry them. The three required heads end with identical weights within every pair. All fits converge. Exact agreement on every state gives task agreement at every later visit by induction.

The signed initialization uses independent signs for the initial output coefficients. The separate zero initialization makes any untouched head return zero by the strict positive threshold rule. The input matrix is shared across both initializations for each seed. The 32 seeds are the independent experimental units. Repeated histories and visits do not add roots.

| Initial heads | Target | Correct rows | Seeds with a distinction at visit 1 | At visit 2 | Indefinitely |
|---|---|---:|---:|---:|---:|
| Signed | Task only | 512/512 | 30/32 | 26/32 | 24/32 |
| Signed | Canonical | 512/512 | 0/32 | 0/32 | 0/32 |
| Zero | Task only | 512/512 | 0/32 | 0/32 | 0/32 |
| Zero | Canonical | 512/512 | 0/32 | 0/32 | 0/32 |

## What the fractions measure

With a uniform task and two independent uniform starting states within that task, each seed has 64 equally likely ordered pairs, including equal draws. Average the fraction with unequal current states equally across the 32 seeds. Under signed task-only training the means are

| Visit | Exact mean disagreement | Percent |
|---:|---:|---:|
| 0 | 3/4 | 75.00% |
| 1 | 399/1024 | 38.96% |
| 2 | 245/1024 | 23.93% |
| 4, 8 and 120 | 49/256 | 19.14% |

The 24/32 result counts seeds with at least one surviving pair. The 19.14% figure uses random pairs, weighted equally by seed. A task answer alone could never separate the two arms on this domain.

## Why a finite run settles persistence here

A deterministic system with sixteen states has 120 unordered pairs of unequal states. If a pair is still unequal after 120 updates, its path from visit zero has visited 121 unequal pairs. Equality would have been absorbing. Some unequal pair has repeated, and the deterministic pair trajectory therefore cycles forever. [Independent tests](test_control.py) instead follow ordered pairs until they coincide or repeat, then compare the result for every seed and arm.

The denominator and proof rely on a closed deterministic finite state. The result applies to this cell, including its random untouched heads. Modern transformer training couples updates across many parameters and may reset or reread state. This pilot gives no frequency estimate for those models. The next empirical question is whether any residual differences affect a separately defined downstream decision under an authorized intervention. A persistent distinction without demonstrated causal use supplies no evidence of a plan.

[Training and scoring](control.py) · [All paired observations](control.json) · [Proof conditions](PROOFS.md)

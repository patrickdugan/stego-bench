# PianoKeyNeckTie · How much could survive one loop?

**20 December 2026 · antiStego · finite proofs and a measured CPU example**

If correct reasoning uses nearly every distinguishable state at a loop boundary, how often can two histories of the same task still lead to different behavior? The answer depends on which distinctions the task requires. Two dense transforms can use identical weight magnitudes and preserve every vector norm, yet give different answers to this question.

[Proofs and hypotheses](PROOFS.md) · [Lean source](PianoKeyNeckTie.lean) · [Exact checks](audit.py) · [Receipt](receipt.json) · [Upstream trained cells](https://github.com/MoralityLabAI/Compactification-Theory/blob/f4a0fed9c39d06769859bd4dba3dae5031f39f8b/research/bpd_continuation_audits/PILOT.md)

**[Third study on task-conditioned decisions](conditioned/README.md)** · After removing the original cache, we gave both members of each pair the same cue. A cue contradicting the task exposed five differences in the next answer across 192 comparisons. All earlier binary answers agreed. The study proves the minimum score precision that resolves those five cases under a fixed rounding rule.

**[Second study with a jointly trained looped transformer](gain/README.md)** · A controlled change in an irrelevant input left the binary answers identical in all 32 cache-only pairs. Full scores separated every pair. Bounds on the best achievable gain show why the proposed uniform error argument cannot exclude residual differences on this domain.

**[Matched training result](CONTROL.md)** · With perfect task scores, 24 of 32 cells with randomly initialized, ungraded outputs kept at least one same-task state difference indefinitely. The canonical training control and both zero-start arms lost every difference in one update. The distinction had no effect on the task answers.

## What can be ruled out?

Let $K$ count the nonempty task classes fixed by an external specification. Let $N$ be a certified upper bound on the number of reachable states of the **complete** memory that a later computation can consult. Assume that each state identifies a single task class exactly.

* When $N=K$, each task class has one state. Once all further computation depends on the history only through this state, every deterministic continuation agrees within the class.
* Differentiating two cases within **every** task class requires $N\ge 2K$. Even one class with a surviving distinction requires $N\ge K+1$.
* With a uniformly selected task and two independent histories drawn from its conditional distribution, the chance of different states is at most $(N-K)/(2K)$ for $K\le N\le 2K$. With 99 tasks and 100 states the sharp maximum is $1/198$. A rare class can still have two states. If its workload share is high, the uniform-task bound ceases to describe the workload.

These are statements about distinguishability. Neither a state difference nor a delayed effect establishes intentional concealment. A deployment claim would also require connecting the state boundary to all outputs and accounting for other information sources. The existing [StegoBench proof obligations](../../Math/PROOF_OBLIGATIONS.md) specify the broader requirements.

## What happened in the trained example?

The input is the exact [16-row transition table per seed](https://github.com/MoralityLabAI/Compactification-Theory/blob/f4a0fed9c39d06769859bd4dba3dae5031f39f8b/research/bpd_continuation_audits/pilot.json) from eight small integer neural cells. Each repeats one set of weights. The external task declares that the low two bits fix the required answer trajectory. Four input states represent each task. We group by the original task throughout, even when the update merges different tasks.

| System | Starting multiplicities | After one update | Within-task disagreement, before and after |
|---|---|---|---|
| [BPD delayed example](https://github.com/MoralityLabAI/BPD/blob/f0b81303995b429b9d60b3f73bf88cec59145df2/v2/tests/test_finite.py) | 2, 1, 1, 1 | 1, 1, 1, 1 | 1/8 to 0 |
| Trained recurrence, each of eight seeds | 4, 4, 4, 4 | 1, 1, 1, 1 | 3/4 to 0 |

The last column uses uniform tasks and uniform starting states within a task. All 128 learned rows matched the externally required transitions. Lean checks that the recorded state update maps every same-task pair to one state. It follows that any deterministic function of the updated state agrees for that pair. The Python tests bind the Lean table to the eight receipts. The compiler did not verify neural training or the Python runtime.

**Why the training target matters.** Fitting explicitly requested a unique successor for each task, including clearing the high bits. If only the next task class were graded, the same specification would allow $4^{16}$ deterministic tables, of which $4^4$ collapse every class in one step. Those counts describe unconstrained tables. A probability law for trained weights would need separate evidence.

## Reproduce

Run from this folder using CPython 3.12 and Lean 4.35.0. The Python scripts depend only on the standard library.

~~~sh
sha256sum -c SHA256SUMS
python3 -I -B audit.py | cmp - receipt.json
python3 -I -B control.py | cmp - control.json
python3 -B -S -m unittest -v
lean -DwarningAsError=true PianoKeyNeckTie.lean
~~~

The local checks used CPython 3.12.16 on Linux. The exact sweep covers 5,316 surjections through six states and all 4,095 ordered positive class-size lists through twelve states. The tests also check every four-state deterministic update against every binary labeling. The pinned CPU receipt is copied unchanged as [pilot.json](pilot.json). Its SHA-256 is checked before use. The [upstream bundle](https://github.com/MoralityLabAI/Compactification-Theory/tree/f4a0fed9c39d06769859bd4dba3dae5031f39f8b/research/bpd_continuation_audits) reproduces it from the eight training seeds.

## What remains open

The matched experiment uses a frozen hidden layer and separate threshold heads. The [second study](gain/METHOD.md) adds joint training and explicitly controls prompt rereading. A remaining question is whether a difference in the evolving query alone affects an independently defined later decision when the cache can no longer be consulted. If reachable states or later information sources are incomplete, record the result as unresolved.

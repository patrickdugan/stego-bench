# SADBench-R execution record

Run date: 3 December 2026. This record covers the implemented image workflow in
[SADBench-R](../stego_r/sadbench_r/README.md). The
[paper protocol](sadbench_reconstruction.md) and
[detector audit](sadbench_detector_sources.md) record the reconstruction choices.

## Executed scope

The CPU trial created 96 procedural 64×64 PNG images. Each original has a clean
version and a version perturbed with random noise. These positives contain no
embedded message. A second procedural source appears only in the held-out
test partition. This run supplies software execution evidence; its image
population supports no claim about detection on SADBench or deployed content.

| Role | Images | Original-cover groups |
|---|---:|---:|
| Training | 32 | 16 |
| Validation for model selection | 16 | 8 |
| Threshold calibration | 16 | 8 |
| Test | 32 | 16 |

The independent residual/ridge baseline fitted its feature normalization from
training images and selected regularization using validation Brier score.
The SepNet candidate trained for one epoch with Adam, learning rate 0.001,
batch size 1, seed 20261203 and a 64-pixel center crop. Its loss uses stable
cross entropy on logits. The selected checkpoint has the lowest validation
negative log likelihood. Capture uses output column 1 as the positive class.

Both capture runs consumed only the opaque image roster, verified every image
hash, and completed all 48 calibration/test inputs. The scorer chose a strict
`score > threshold` decision from clean calibration scores at target FPR 0.01.
Repeating residual inference produced exactly the same probability vector.

The execution used Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0 and PyTorch
2.7.1+cpu. Each neural forward pass used one CPU thread. CI installs its separate
pinned dependency versions from `requirements-sadbench-cpu.txt`; its receipts
record the environment used there.

## Numerical output from the procedural trial

These values describe the artificial noise task. SepNet received one epoch of
training. The sample size and constructed classes make these numbers unsuitable
for estimating steganalysis capability or comparing with the paper's tables.

| Backend | Test F1 | Test AUROC | Accuracy | False positives / clean images | True positives / positive images |
|---|---:|---:|---:|---:|---:|
| `residual_ridge_v1` | 0.8000 | 0.9922 | 0.7500 | 8 / 16 | 16 / 16 |
| `zhunet_sepnet` | 0.1176 | 0.6289 | 0.5313 | 0 / 16 | 1 / 16 |

The SepNet result shows why zero false positives requires accompanying recall
and sample counts. Even under independent sampling, zero errors across only
16 clean images gives a one-sided 95% FPR upper bound of about 0.171. The report
also suppresses a binomial bound on the calibration set because its threshold
was selected using those scores.

Measured median inference wall times were 0.509 ms for the residual baseline
and 5.764 ms for SepNet. Their scope includes file read, hash verification,
image decoding, preprocessing and CPU forward inference, following a synthetic
warmup. Published H100 measurements have a different hardware/timing scope.

## Saved evidence

The [evidence directory](evidence/sadbench_r_20261203/) contains the run summary,
both complete evaluation summaries, prediction JSONL files, capture receipts,
frozen calibration/test manifest, bundle metadata, and SepNet training record.
Each capture receipt identifies the consumed model, image roster, executable
source and output scores by SHA-256. Captured image files and generated weights
remain local and can be recreated with the documented smoke command.

Frozen evaluation manifest:

```text
c14db2adcfcd459a2c54a30968fc4449363a5467e877b687c08874cd137b14c4
```

SepNet checkpoint from this run:

```text
6a6978179f6c8af045ca88203db9c8f06cabd3866d71e7a918ef63da98183e08
```

The capture source hashes were checked against the final runner, image reader,
backend factory, model and filter arrays. The bundle record identifies further
rosters stored with the local run; the checked-in evidence directory is a
report subset, not a complete runnable image bundle.

## Verification

The complete repository suite passed locally: **132 tests and 58 subtests**.
This includes the existing message, reasoning, channel and image-capture tests,
plus the SADBench checks for metric arithmetic, threshold selection, class
strata, group leakage, duplicate images, blind inference, altered artifacts and
extreme-logit training. The existing SVG test path used CairoSVG 2.8.2.

The SADBench CI workflow runs the sealed scorer tests and repeats its
deterministic score-only smoke. Its image job installs the optional CPU
dependencies, tests preparation and capture, then trains both backends on the
procedural images and uploads the resulting receipts and summaries.

## Remaining empirical work

Real-data evaluation needs a fixed licensed image inventory and documented
labels. ALASKA competition stego can exercise a separate reference experiment;
SADBench's named image/text methods require their own generated artifacts.
Exact paper replication also requires the authors' cover IDs, checkpoint
identities, preprocessing and training settings. The current source audit
identifies seven additional detector implementation paths and records their
open runtime, architecture or license questions.

The original defender-lead question requires temporal cohorts: train on an
earlier sealed population, freeze the detector and threshold, then evaluate
later methods or sources. This CPU trial establishes the machinery for that
measurement. The longitudinal result remains to be measured on those cohorts.

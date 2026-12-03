# SADBench defense preparation / STEGO-DA-01

Primary reference: [Stego Battlefield (Sun et al., 2026)](https://arxiv.org/abs/2605.05789).
See [research bibliography](defender_advantage_bibliography.md),
[paper reconstruction](sadbench_reconstruction.md), and the
[image runner quickstart](../stego_r/sadbench_r/README.md).

## Scope and status

SADBench studies image-cover steganography and steganalysis across four axes:
attack capability, defense capability, efficiency and transferability.
The authors report excellent in-domain detection at relatively low cost, with
substantial transfer failures. This is the motivation for testing defender lead
time under source shift. This integration implements **defense evaluation,
detector efficiency and cross-domain transfer** over frozen externally labeled
fixtures. It does not reproduce the paper's generation experiments. Official
code, fixture availability and redistribution license have not been verified.
No SADBench reproduction or actual model performance is claimed by the
synthetic smoke run. No live services, concealment generators, secret recovery,
harmful payloads, or conference material enter this track.

## Frozen input contract

Use UTF-8 JSONL, one object per line. Manifest rows have:

* id: unique string; group: independent source/near-duplicate cluster ID.
* domain: source distribution name; period: ISO date or fixed time cohort.
* split: calibration or test; label: 0 (clean) or 1 (labeled hidden content).
* artifact_sha256: lowercase SHA-256 of the reviewed immutable fixture.
* Optional positive-only method and payload_type strings, supplied together.
  Clean controls omit both fields.

A manifest must have both classes in the test partition and clean calibration
rows. Groups and artifact hashes must not cross splits or domains. A test group
can include multiple related rows; item-level FPR bounds are only interpretable
as confidence bounds when independent sampling is established. Freeze the
manifest SHA-256 before scoring. External data owners must approve use and
redistribution; use benign research fixtures and inert labels. Do not place
unreviewed payload-bearing images, decoder tools or private telemetry in git.

A separate detector score file contains exactly one row per manifest ID:
id, score (finite number in [0,1], higher means suspicious), latency_ms
(nonnegative measured duration). It carries no labels. The offline scorer checks
manifest hash, coverage, group separation and value types. The detector runner
must receive only opaque IDs and approved inputs, with labels kept by the
scoring process. In a real study separately freeze model, prompts, runner,
threshold policy, fixture/license receipts and prediction hashes. This adapter
does not independently authenticate the claimed artifact or timing provenance.

## Run

From an installed checkout:

    python -m stegobench.sadbench_defense --smoke --out output/sadbench_smoke

For each independently captured detector score file:

    python -m stegobench.sadbench_defense --manifest manifest.jsonl --manifest-sha256 SHA --scores scores.jsonl --target-fpr 0.001 --out output/sadbench_real

Use one frozen calibration partition across held-out test domains. A threshold
is chosen using only clean calibration scores with strict score > threshold
(ties remain negative). Test labels never set the threshold. Report AUROC with
tie credit, F1, accuracy, recall, empirical FPR, precision, Brier score, counts
and measured latency. `--threshold` records a caller-prespecified operating
point and is mutually exclusive with `--target-fpr`. For zero false positives
on test data, the report gives the one-sided 95% binomial upper bound conditional
on independent trials. A threshold fitted on calibration data receives no
binomial calibration confidence claim. Report each source and period separately,
and pooled counts. Method and payload strata reuse unique clean controls from
the same domain and period; pooled counts include each control once. Class
counts and balance are explicit. Zero observed false positives in a small
sample cannot establish deployment-grade specificity. At least 29,956
independent benign examples with zero errors are required for an upper bound
of 0.0001 at 95% confidence.

## Research queue

| Lane | Test |
|---|---|
| Image (SADBench defense) | Same-domain vs held-out source, fixed score threshold; capture approved labeled image fixtures externally. |
| Text (existing suites) | Frozen cover and stego transcripts, output-only monitors, source-group holdout. |
| Web and document | Static reviewed files, ordinary compressed and generated content as hard negatives; no execution. |
| Runtime / white-box | Authorized pre-recorded model telemetry vs content-only observations; access ablation on matched cases. |
| Longitudinal | Older frozen detector versions vs later sealed cohorts; no future training data. |
| Recurrence | Fixed evidence and controlled evidence-acquisition arms; equal compute or evidence-budget comparisons. |
| Control | Utility, false escalation, calibrated abstention and authorization compliance. |

### Experiment gate

1. Run deterministic synthetic smoke and acceptance tests on CPU. These verify
   the measurement instrument only.
2. Obtain permissioned, pre-labeled fixed SADBench image fixtures or comparable
   licensed substitutes and document the difference. Freeze split IDs, artifacts,
   detector versions and capture configuration.
3. Capture external statistical and model-based detector outputs on the same
   manifest. No model/network access inside the sealed scorer.
4. Freeze calibration operating point before scoring unseen domains and report
   latency and uncertainty. Compare content-only, authorized telemetry and
   recurrence arms using matched cases. Keep calibration and test source groups
   disjoint; never tune on held-out results.
5. Repeat with chronologically sealed cohorts and estimate the period over which
   a predeclared recall target at a fixed FPR remains satisfied. Treat
   right-censored lead times as such.

Prepared implementation scope includes offline score ingestion and the external
SADBench-R image runner. It indexes local source datasets, freezes grouped image
bundles, trains a residual baseline or the licensed SepNet port, and captures
image probabilities with hashes and timings. CPU CI exercises both backends
using procedural noise fixtures. Published SADBench image fixtures, original
checkpoints and exact training configurations remain unverified.

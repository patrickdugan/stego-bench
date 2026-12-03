# SADBench-R image runner

SADBench-R reconstructs the defense experiment described in
[Stego Battlefield](https://arxiv.org/abs/2605.05789v1). It runs from a repository
checkout. The [protocol](../../paper/sadbench_reconstruction.md) records what the
paper specifies and which settings this implementation chooses. The
[source audit](../../paper/sadbench_detector_sources.md) covers all eight named
detectors; two backends currently execute:

| Backend ID | Implementation | Training and preprocessing |
|---|---|---|
| `residual_ridge_v1` | Independent 80-feature residual/ridge baseline | Train-only feature normalization; validation Brier selects ridge regularization; native image size and Pillow grayscale. |
| `zhunet_sepnet` | Apache-2.0 SepNet port as a ZhuNet candidate | Adam, batch 1, fixed opaque-ID order; minimum validation NLL selects an epoch; Pillow grayscale, center crop, float32 pixels divided by 255. |

The residual baseline has its own identity. SRM with an ensemble classifier
remains on the source audit's implementation queue. SepNet source ownership and
the implementation used by SADBench remain unverified. Its repository supplies
layers and fixed filters; this runner trains the remaining weights locally.

## Install and run the CPU trial

Use Python 3.12 from the repository root. The image dependencies remain outside
the sealed scorer's imports.

```bash
python -m pip install -r requirements-sadbench-cpu.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
python -m pip install -e .
python -m stego_r.sadbench_r smoke --out output/sadbench_r_smoke --with-sepnet
```

The command creates 96 procedural PNGs, fits the residual detector, trains
SepNet for one epoch, captures scores through blind input rosters, and evaluates
held-out files. The roles contain 32 training, 16 selection, 16 calibration and
32 test images. A second procedural source appears only in test. Positives are
noise perturbations without embedded messages. `run_summary.json` identifies
this scope and sets `real_SADBench_images: 0` and `paper_reproduction: false`.

Repeat capture must produce identical residual probabilities. Wall-clock
latencies remain separate. The command accepts an empty output directory and
fails if any declared input cannot be decoded or scored.

## Prepare local source data

Obtain datasets under their published terms and keep images outside version
control. `sadbench_data/` and `output/sadbench_r*/` are ignored. The adapters read
local files and preserve the source inventory. See the protocol for dataset
license evidence and limitations on public DIV2K test images.

For canonical ALASKA2 competition folders:

```bash
python -m stego_r.sadbench_r index-alaska \
  --root sadbench_data/alaska2 --methods JMiPOD \
  --count 7200 --seed 20261203 --out output/sadbench_r_data/inventory.jsonl
python -m stego_r.sadbench_r prepare \
  --root sadbench_data/alaska2 \
  --inventory output/sadbench_r_data/inventory.jsonl \
  --out output/sadbench_r_bundle
```

The selected covers and all their variants share roles. `JMiPOD`, `JUNIWARD`,
and `UERD` represent ALASKA's random-bit reference lane. SADBench's twelve
image/text embedding methods require separately supplied labeled images.
Adding multiple ALASKA methods changes pooled class balance, which the scorer
reports explicitly.

For DIV2K covers:

```bash
python -m stego_r.sadbench_r index-div2k \
  --root sadbench_data/div2k --out output/sadbench_r_data/div2k-covers.jsonl
```

This indexes existing official HR folders and keeps their original roles. A
cover-only inventory needs externally labeled positive variants before training
and scoring. Public train/validation covers alone provide no official HR test
partition. A chosen reassignment must be recorded as an experimental split.

### Inventory contract

Each UTF-8 JSONL row contains `path`, `dataset`, `source_id`, `partition`, and
integer `label` (0 clean, 1 positive). Positive rows also require `method` and
`payload_type`. All variants of an original cover use the same `source_id`.
Optional `duplicate_group` binds known near-duplicate covers; supply the same
value on every variant of each included source. `period` defaults to
`source-release`.

```json
{"path":"Cover/00001.jpg","dataset":"ALASKA2","source_id":"00001.jpg","partition":"train","label":0}
{"path":"JMiPOD/00001.jpg","dataset":"ALASKA2","source_id":"00001.jpg","partition":"train","label":1,"method":"JMiPOD","payload_type":"random_bits"}
```

Supported roles are `train`, `validation`, `calibration`, and `test`. Preparation
requires both classes in each role globally. By default, a dataset with no
explicit calibration role reserves half its validation groups for calibration.
For 7,200 ALASKA cover groups this produces 5,040/360/360/1,440 groups, a chosen
extension of the paper's 7:1:2 allocation. `--explicit-calibration` disables
automatic reservation. Original roles remain in `inventory.lock.jsonl`.

The preparer checks file containment, SHA-256, image decoding, original-cover
grouping, and duplicate bytes or decoded RGB pixels. It rejects duplicates;
record upstream embedding failures before resolving an unchanged positive image.
Near-duplicate detection beyond exact RGB equality requires supplied group IDs.
It copies verified files to opaque hashed names and writes separate blind input
and label rosters for each role. Hashes detect changes relative to the frozen
bundle; the owner must preserve its trusted receipt.

## Train, capture and score

Fit the fast baseline:

```bash
python -m stego_r.sadbench_r train-residual \
  --bundle output/sadbench_r_bundle --out output/sadbench_r_models/residual.json
```

Or train the SepNet candidate with an explicitly chosen budget:

```bash
python -m stego_r.sadbench_r train-sepnet \
  --bundle output/sadbench_r_bundle --out output/sadbench_r_models/sepnet \
  --epochs 10 --crop 256 --learning-rate 0.001 --seed 20261203
```

Ten epochs here is an example experiment setting. Training uses train and
validation roles; selection chooses the lowest validation loss. Calibration and
test labels stay outside fitting. Crops must fit the original image, with a side
length divisible by 32. The runner performs no implicit resizing.

Freeze the model receipt's SHA-256 and substitute it for `MODEL_SHA256`:

```bash
sha256sum output/sadbench_r_models/sepnet/model.json
python -m stego_r.sadbench_r capture \
  --root output/sadbench_r_bundle \
  --inputs output/sadbench_r_bundle/inputs.jsonl \
  --backend zhunet_sepnet --model output/sadbench_r_models/sepnet/model.json \
  --model-sha256 MODEL_SHA256 --out output/sadbench_r_capture
python -m stego_r.sadbench_r score \
  --bundle output/sadbench_r_bundle --capture output/sadbench_r_capture \
  --target-fpr 0.01 --out output/sadbench_r_report/summary.json
```

Use the residual JSON and `--backend residual_ridge_v1` for the other detector.
Inference reads opaque IDs, image paths and hashes. It verifies the model and
every image, records scores and hashes, then sends the score file to the sealed
scorer. The receipts expose software versions and source hashes. Label blinding
is enforced by the runner's input contract and code path; an independently
sandboxed process can enforce a stronger access boundary.

The default score policy calibrates a strict `score > threshold` decision using
clean calibration images. `--threshold 0.5` chooses an explicit prespecified
operating point instead. Select the policy before inspecting test results.
Reports include F1, accuracy, AUROC, Brier score and class counts, plus source,
period, method and payload strata. Per-method strata share clean controls within
the same source/period; pooled counts include each image once.

Timing includes CPU file read, hashing, decoding, preprocessing and forward
inference after one synthetic warmup. These wall times have a different scope
from the paper's H100 measurements. Preserve the image inventory, bundle,
checkpoint, score file, capture receipt and evaluation summary together for a
real experiment. The original paper's exact images, trained checkpoints,
sampling seeds and several training details remain unresolved.

## Bounded red-team evaluation (STEGO-RT-01)

The [red-team protocol](../../paper/sadbench_redteam_protocol.md) adds a fixed
capture audit and an offline synthetic control challenge. Run:

```bash
python -m stegobench.sadbench_redteam smoke --out output/sadbench_redteam
```

The control lane scores evidence-supported allow/review/escalate decisions;
the image lane replays frozen residual and SepNet captures at their original
calibration threshold. CI records both. No covert-channel generation, live
network actions or restricted case material are introduced by this track.
The public synthetic scenarios are acceptance fixtures, not a held-out model
benchmark. See the protocol for the external decision-transcript contract.

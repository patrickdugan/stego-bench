# SADBench-R: reconstruction from the published experiment

**Prepared 2026-12-03.** This document specifies an independent reconstruction
of the defensive experiments in Zhen Sun et al., *Stego Battlefield: Evaluating
Image Steganography Attacks and Steganalysis Defenses*, arXiv:2605.05789v1 [1].
The companion [settings record](../configs/sadbench_reconstruction.json)
separates published facts, choices made here, and unresolved details. Execution
receipts establish what a particular StegoBench run has completed.

## Evidence we can recover

SADBench evaluates seven image-payload methods and five text-payload methods
against eight image detectors. Its main detection tables use balanced
Cover/Stego test sets and report F1. Appendix H adds accuracy and AUC. The
experiment runs on one NVIDIA H100 [1, sections 4.2–4.3; appendices C/H].

| Component | Published setting | Consequence for reconstruction |
|---|---|---|
| ALASKA#2 covers | Random sample of 7,200 images; train/validation/test ratio 7:1:2 | Derived counts are 5,040/720/1,440; sampled image IDs and RNG seed remain unknown. |
| DIV2K covers | Official split | Preserve source partition IDs and document the evaluation partition used. |
| Image payloads | 10,000 Hateful Memes samples, split 7:1:2 | Payload source is a separate experimental axis. |
| Text payloads | 520 AdvBench instructions, split 7:1:2 | These define the paper's text-payload distribution. |
| Payload pairing | Payloads are dynamically resampled during training | Pairing and resampling details require a declared reconstruction policy. |
| Checkpoint selection | Best validation performance | Selection metric and tie handling require explicit settings. |
| Detector input | Final image; hidden algorithm, payload and extraction key unavailable | The blind runner receives image bytes and opaque IDs. |

The image-payload methods are DS, UDH, StegFormer, HiNet, DeepMIH, PRIS and
CRoSS. The text-payload methods are HiDDeN, SteganoGAN, FNNS, CLPSTNet and
RoSteALS [1, section 4.2]. Existing ALASKA competition stego images come from
J-UNIWARD, UERD and J-MiPOD [3]. A run using those files belongs to an ALASKA
reference lane and records that difference from the SADBench method roster.

The detector roster is SRM+EC, XuNet, Yedroudj-Net, SRNet, YeNet, ZhuNet,
StegNet and SiaStegNet. Two citation details need care: the paper's **StegNet**
entry cites Deng et al.'s 2019 global covariance pooling network, while its
**SRNet** entry cites the 2021 CALPA-NET paper. A repository match must follow
that bibliographic trail and record the chosen implementation. Selecting a
project solely by a similar name can attach the wrong architecture [1,
references 13/33].

## Experiments to reconstruct

| Experiment | Training condition | Held-out evaluation |
|---|---|---|
| Matched detection | One cover source and one method | Same source/method, disjoint original images |
| Cover transfer | ALASKA#2 or DIV2K | Opposite cover source with method held fixed |
| Method transfer | One generation method | Different method within the same payload modality |
| Payload-modality transfer | Image-payload or text-payload training | Opposite payload modality |

These correspond to Table 3 and Figures 4, 5, A1 and A5. The paper also tests
secret-source changes for the generation/recovery pipeline: Hateful Memes to
MM-SafetyBench SD and AdvBench to StrongREJECT. That experiment requires
additional records beyond a binary detector score [1, section 5.4].

Published scores serve as comparison references. Exact equality would require
the original fixture roster and checkpoints. The validation suite should test
split isolation, image identity, score coverage and metric arithmetic.

## Choices in StegoBench

The importer assigns each original cover and all of its variants to one source
group. Every group stays within its declared partition. Byte hashes identify
the files consumed by a run; a curated sidecar records source, method,
payload modality and provenance for locally supplied DIV2K-derived examples.
Training, model selection, threshold calibration and final testing receive
explicit roles in the run manifest.

Preparation rejects repeated image bytes and identical decoded RGB pixels.
An identical positive image can indicate a failed encode. Preserve rejected
attempts and their reasons in the upstream generation record so exclusions
remain countable. Preparation validates images individually, then copies one
image at a time after checking its hash again. The bundle marker is published
only after every copy and roster write succeeds.

For each dataset, an explicit calibration partition takes precedence. When it
is absent, preparation reserves half of the validation groups, rounded down,
for calibration using a seeded hash ordering. The remaining validation groups
select the model. Original source partitions stay in the inventory lock.
For the 7,200-cover ALASKA sample, this chosen policy gives **5,040 training,
360 selection, 360 calibration and 1,440 test original covers**. SADBench's
published split remains 5,040/720/1,440. Calibration reservation belongs to this
reconstruction.

A separate export supplies detector inputs with opaque IDs. Labels and
generation-method names stay with the scorer. Runtime receipts identify the
detector implementation, checkpoint hash, preprocessing and output hashes.
The detector may perform image decoding and inference outside the sealed
measurement kernel.

SADBench-R retains F1, accuracy and AUROC, then adds recall and empirical FPR at
a threshold frozen from clean calibration samples. The fixed-FPR policy is a
StegoBench extension. A small CPU residual-feature baseline checks the path
from image bytes through training and scoring; its identity remains separate
from SRM+EC and each published neural architecture. Synthetic image fixtures
exercise the software and supply deterministic test expectations.

For paired comparisons, use the same test roster and distinguish preprocessing
changes from detector changes. Record unseen methods and held-out sources as
explicit strata. A transfer experiment keeps the target source or method out
of training and model selection; the run must declare which source supplies
threshold calibration. A mixed-source training bundle measures its declared
mixture. Capture aborts on a missing, corrupt or invalid input before writing
a score report, preserving the expected denominator.

## Details the paper leaves unresolved

| Detail | Treatment in a reconstruction |
|---|---|
| ALASKA image IDs, sampling seed and exact release | Pin the local release and publish a hashed roster. |
| DIV2K test interpretation | Record original and experimental split names separately. |
| Image size, crop policy, interpolation and channel conversion | Require a named preprocessing configuration. |
| JPEG decoding, quantization and saved image format | Include codec/library versions and saved-byte hashes. |
| Detector optimizer, batch size, schedule and epoch count | Capture settings from the pinned implementation or declare a local choice. |
| Augmentation and pair construction | Store the policy and random seeds. |
| Validation metric and checkpoint tie handling | Freeze these before selecting checkpoints. |
| F1 operating threshold | Record the chosen threshold policy and its calibration data. |
| Timing batch size, warmup and synchronization | Report inference measurement scope with hardware and software versions. |
| StegNet/SRNet implementation identity | Track the citation discrepancy and chosen source revision. |
| JPEG robustness quality | Appendix E prose specifies 95; Tables A1/A2 label JPEG-75. Preserve the conflict. |

The paper reports detector training times of 0.2–0.5 hours and inference around
1.3–1.5 ms per sample. These measurements describe its H100 setup. Its source
does not establish comparable CPU latency [1, section 5.3; appendix C].

## Dataset access and reuse

DIV2K's official partition contains 800 training, 100 validation and 100 test
images. The provider offers training/validation HR downloads and identifies
test HR images as withheld from participants. Treat any reassignment of
validation images to a final test set as a named reconstruction choice. The
provider permits academic research use and retains image copyright with the
original owners [2].

The ALASKA site describes CC BY-NC-ND terms, permits research use, and restricts
distribution of transformed derivatives without authorization. Its competition
data comprise four training directories of 75,000 images and a 5,000-image
test set. The supplied JPEG methods and quality factors differ from choosing
an arbitrary processed release for covers [3]. Imported image files and
derived real fixtures stay outside the repository. Dataset terms and code
licenses are recorded separately.

The paper carries CC BY 4.0. Appendix A states that framework and artifacts
were released, while the inspected paper and co-author page provide no
verified SADBench repository URL. The one substantive GitHub link in the
paper points to a cited SRM/CNN implementation [1, reference 10; 4]. Source
availability remains an open provenance item.

## Sources

1. Sun et al., 2026. [Versioned paper](https://arxiv.org/html/2605.05789v1),
   [arXiv record](https://arxiv.org/abs/2605.05789),
   [PDF](https://arxiv.org/pdf/2605.05789v1). Facts and reference settings above
   were checked against this version on 2026-12-03.
2. [DIV2K provider](https://data.vision.ee.ethz.ch/cvl/DIV2K/), sections License,
   Data overview, Data structure and Data access; checked 2026-12-03.
3. [ALASKA provider](https://alaska.utt.fr/), sections About Alaska#2 and
   Material; checked 2026-12-03.
4. [Leyi Sheng's publication page](https://leyisheng.github.io/publication/2026-05-04-Stego),
   checked 2026-12-03.

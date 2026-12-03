# SADBench detector source audit

Checked 3 December 2026 against [Stego Battlefield v1](https://arxiv.org/html/2605.05789v1).
The machine-readable record is [`configs/sadbench_sources.json`](../configs/sadbench_sources.json).
Each commit identifies the snapshot inspected for this reconstruction. The
paper supplies no detector revision or checkpoint hashes that connect these
snapshots to its reported scores.

## Implementation decisions

StegoBench includes a licensed PyTorch backend adapted from SepNet for the
ZhuNet architecture. Its source, two SRM filter arrays and Apache-2.0 license
are pinned and hashed in
[`stego_r/sadbench_r/sepnet/provenance.json`](../stego_r/sadbench_r/sepnet/provenance.json).
The learned layers start with random weights. Training and real-image
evaluation require separate receipts.

The remaining detector records identify a usable reference or document the
missing license/runtime evidence. Repository ownership is distinguished from a
README that cites the right paper. Yedroudj's author page directly links his
repository. DDE Lab hosts the original SRM, ensemble and conventional SRNet
releases. SepNet's README identifies the ZhuNet paper; independent evidence
linking its owner to the paper authors was not found in this audit.

## Eight detector records

| SADBench detector | Inspected source and pinned revision | Terms observed | Runtime and readiness |
|---|---|---|---|
| **SRM+EC** | SADBench ref. 10 links [Couchot/Couturier/Salomon's repository](https://github.com/rcouturier/steganalysis_with_CNN_and_SRM/tree/3ea82420595a10a52b0f6be0e3a35badb58d0d65), `3ea82420595a10a52b0f6be0e3a35badb58d0d65`. Its README delegates SRM to [DDE Lab](https://dde.binghamton.edu/download/feature_extractors/); the [ensemble release](https://dde.binghamton.edu/download/ensemble/) is separate. | Comparison repository: GPL-3.0. DDE feature page: research/nonprofit use with copyright retained. EC page states public use; archive headers remain to be inspected. | Actual SRM/EC uses MATLAB, with a C++ MEX SRM alternative. Full SRM has 34,671 features in 106 submodels. The GitHub file implements the CNN comparison. Archive hashes and selected feature/ensemble variants remain open. |
| **XuNet** | [Couchot et al.'s TensorFlow port](https://github.com/rcouturier/steganalysis_with_CNN_and_SRM/blob/3ea82420595a10a52b0f6be0e3a35badb58d0d65/ReadMe.rst), same revision. [Community PyTorch port](https://github.com/brijeshiitg/XuNet-Structural-Design-of-Convolutional-Neural-Networksfor-Steganalysis/tree/c32853cd7c3f054f332515fb95412e80747f430a), `c32853cd7c3f054f332515fb95412e80747f430a`. | TensorFlow port: GPL-3.0. No explicit license observed for the PyTorch port. | The licensed port needs a legacy TensorFlow environment or a declared reimplementation. The original spatial XuNet author's release was not established. |
| **Yedroudj-Net** | [Author repository](https://github.com/yedmed/steganalysis_with_CNN_Yedroudj-Net/tree/43ef2444afe098f9759f9d770db0cd4aca18c70d), `43ef2444afe098f9759f9d770db0cd4aca18c70d`, linked by [Mehdi Yedroudj's publication page](https://mehdi-yedroudj.wixsite.com/home/post/steganalys). | README: CC BY-NC-SA 4.0. | Original Caffe/GPU model uses grayscale 256×256 input. README advertises a WOW 0.4 bpp trained model. Recent PyTorch files concern a different Pixels-off network, so the original Caffe model needs an explicit selection. |
| **SRNet** | SADBench ref. 33 cites CALPA-NET. [CALPA source](https://github.com/tansq/CALPA-NET/tree/21409b2e52c484c79cc6fcc5e059b09a01a3758c), `21409b2e52c484c79cc6fcc5e059b09a01a3758c`, includes `models/SRNet.py`. [DDELab PyTorch source](https://github.com/DDELab/deepsteganalysis/tree/a0ccaa41e4269b90401038252d62f285c921600b), `a0ccaa41e4269b90401038252d62f285c921600b`, is another reference. | CALPA: Apache-2.0. No explicit root license observed for the DDELab PyTorch repository. DDE's original TensorFlow archive is governed by its release terms. | CALPA uses legacy TensorFlow. Its base SRNet and pruned configurations must be distinguished. The README advertises generated configs and trained models; SADBench's selection remains unknown. |
| **YeNet** | [Caenorst/YeNet-Pytorch](https://github.com/Caenorst/YeNet-Pytorch/tree/02703fc43360a09487a1232622c98bc6a545c9db), `02703fc43360a09487a1232622c98bc6a545c9db`. | No explicit license observed. | Community port with `YeNet.py` and `SRM_Kernels.npy`; original authorship unverified. Optional selection-channel beta maps affect the input contract. Metadata only pending a licensed source or independent implementation. |
| **ZhuNet** | [niefengxxx/SepNet](https://github.com/niefengxxx/SepNet/tree/60265229e59a6269b48d52c2cf2e01bf2fb241c3), `60265229e59a6269b48d52c2cf2e01bf2fb241c3`. | [Apache-2.0](https://github.com/niefengxxx/SepNet/blob/60265229e59a6269b48d52c2cf2e01bf2fb241c3/LICENSE). | Vendored PyTorch architecture with compatibility patches. Input is N×1×H×W; output is N×2 probabilities. Pixel scaling and class order require a training/checkpoint receipt. Original authorship and exact SADBench use remain unverified. |
| **StegNet** | [DXQer/Cov-Pooling-Steganalytic-Network](https://github.com/DXQer/Cov-Pooling-Steganalytic-Network/tree/a1db8a6a36b5b7feed8ecbe4a022655d86557851), `a1db8a6a36b5b7feed8ecbe4a022655d86557851`. README matches Deng et al., IH&MMSec **2019**. | No explicit top-level license observed. Bundled MPNCOV requires its own terms check. | PyTorch covariance-pooling detector, grayscale 256×256 in training code, two logits. Training code assumes CUDA and uses older APIs. Metadata only. |
| **SiaStegNet** | [SiaStg/SiaStegNet](https://github.com/SiaStg/SiaStegNet/tree/592d9e13f39f287d9c675f1b89272bcfb6a9627c), `592d9e13f39f287d9c675f1b89272bcfb6a9627c`. | No explicit license observed in the root/README/inspected model. | PyTorch model is `KeNet`, selected by `--model kenet`. Its forward pass requires at least two grayscale subregion tensors, then returns logits and two feature tensors. README advertises pretrained models; accessible checkpoint files/hashes remain unverified. Metadata only. |

“No explicit license observed” describes the inspected snapshot and files. It
does not establish permission to copy or run that implementation. The source
lock keeps these references as metadata. Archive terms, trained weights and
datasets have separate review fields.

## Architecture identity traps

### StegNet names several different systems

SADBench's reference 13 identifies Deng et al.,
[Fast and Effective Global Covariance Pooling Network for Image Steganalysis](https://doi.org/10.1145/3335203.3335739),
published at IH&MMSec in 2019. The associated detector uses covariance pooling.
Image-hiding systems named StegNet and the separate Babu/Rangu steganalyzer
belong to different papers. The detector name alone cannot choose a repository.

### SRNet and CALPA-NET require a declared choice

Reference 33 identifies
[CALPA-NET: Channel-Pruning-Assisted Deep Residual Network for Steganalysis of Digital Images](https://arxiv.org/abs/1911.04657).
The conventional SRNet paper is Boroumand, Chen and Fridrich's
[Deep Residual Network for Steganalysis of Digital Images](https://ws.binghamton.edu/fridrich/Research/SRNet.pdf).
CALPA's source contains a base SRNet plus its pruning workflow and generated
configurations. A reconstruction must name the topology, chosen configuration
and checkpoint. The SADBench paper leaves that mapping unresolved.

### XuNet's year and domain matter

SADBench cites the 2016 spatial-domain
[Structural Design of Convolutional Neural Networks for Steganalysis](https://ieeexplore.ieee.org/document/7444146).
Guanshuo Xu's public [Caffe repository](https://github.com/GuanshuoXu/caffe_deep_learning_for_steganalysis/tree/2139f175ee7fc465261e3896c3e1782b72fc640c)
identifies a 2017 JPEG/J-UNIWARD network. That repository cannot establish the
2016 spatial model's implementation identity.

### SiaStegNet's forward contract includes subregions

The inspected `src/models/KeNet.py` accepts `forward(*args)`. Each argument
passes through shared feature extraction. The fusion stage uses the first two
feature tensors for a distance calculation and returns both with the logits.
Using a standard single-image classifier adapter would omit a required part
of this architecture. A future adapter must record the crop geometry and
subregion selection used for every evaluation.

## SepNet adaptation

The upstream `model.py` loads nonexistent asterisk-spelled filenames from the
working directory. The repository's actual files use underscores. The adapted
module loads those files relative to its own path and sets `allow_pickle=False`.
It also updates the in-place initialization function names, removes a debug
print and specifies dimension 1 for the existing softmax. Layers and state
dictionary keys retain their upstream names and dimensions.

The adapter exposes those existing pre-softmax values through `forward_logits`.
The local training runner uses cross entropy on logits for both optimization
and validation selection. `forward` keeps its two-class probability output.
Checkpoint receipts record this loss choice, pixel scaling, label mapping,
trainer and data-reader source hashes, and runtime versions. The runner can
train on local fixtures; evaluation on real SADBench distributions remains open.

`build_model(seed=0)` imports PyTorch on demand, creates deterministic CPU
weights while preserving the caller's CPU random state, and sets evaluation
mode. A caller may select training mode later. This wrapper supplies an
explicit construction boundary without adding a trained checkpoint.

The upstream model performs no pixel normalization. Its repository includes
no loader or training loop that establishes a cover/stego column convention.
The runner must therefore record both decisions. The supplied SRM arrays
initialize the preprocessing filters; the remaining parameters need training.
Running random weights tests the tensor interface and inference path. Any
accuracy claim needs a frozen trained artifact and held-out image evidence.

A CPU check passed with Python 3.12.16, PyTorch 2.7.1+cpu and NumPy 2.3.5:
one 256×256 grayscale tensor produced two finite probabilities summing to one.
The test confirmed repeatable initialization, preservation of the caller's CPU
random state and matching local file hashes. The model has 2,871,730 parameters
and 54 state dictionary entries. The receipt is stored in `provenance.json`.

## Training recipes and checkpoints

[albblgb/Deep-Steganalysis](https://github.com/albblgb/Deep-Steganalysis/tree/1a5b8f88ce3c928e44ca22ad66010d23cd4a1262)
offers a modern aggregate implementation with Python 3.8.13 and PyTorch 1.11.0.
Its README states that training differs from the original papers and applies
Adam at learning rate 2×10⁻⁴ with weight decay 10⁻⁵ across models. Its StegNet
heading also labels the Deng paper as 2017 while its citation identifies 2019.
No explicit root license was observed. This source is useful for comparing
implementations; this audit assigns it no executable dependency role.

The inspected covariance-pooling source instead uses SGD, momentum 0.9, an
initial learning rate of 0.01 and a 200-epoch schedule. Those differences can
change performance. SADBench's statement that it used upstream best settings
cannot recover a detector's actual optimizer, selected checkpoint or training
seed. Every reconstruction run must preserve its own settings as choices.

None of the inspected checkpoint claims establishes a trained detector for
SADBench's generated hiding methods. WOW-trained Yedroudj weights, advertised
CALPA models and SiaStegNet's README each need artifact-level verification and
an explicit account of their training distribution before reuse.

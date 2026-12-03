# SepNet detector adapter

This directory adapts [niefengxxx/SepNet](https://github.com/niefengxxx/SepNet/tree/60265229e59a6269b48d52c2cf2e01bf2fb241c3),
revision `60265229e59a6269b48d52c2cf2e01bf2fb241c3`, under its included Apache-2.0
license. The upstream README identifies the ZhuNet paper,
[Depth-Wise Separable Convolutions and Multi-Level Pooling for an Efficient
Spatial CNN-Based Steganalysis](https://ieeexplore.ieee.org/document/8809687).
The relationship between the repository owner and the paper authors remains
unverified. SADBench's exact ZhuNet implementation also remains unverified.

`provenance.json` records the original source and asset hashes, the local file
hashes, and each compatibility change. The supplied filter arrays and license
are copied unchanged. The architecture and state dictionary keys follow the
upstream source. This backend carries its own Apache-2.0 terms.

## Interface

```python
from stego_r.sadbench_r.sepnet import build_model

detector = build_model(seed=0)
probabilities = detector(images)  # N x 1 x H x W -> N x 2
logits = detector.forward_logits(images)  # use with cross_entropy for training
```

PyTorch loads only when `build_model` is called. Construction uses deterministic
CPU initialization and preserves the caller's CPU random state. The factory
sets evaluation mode. Training code can call `detector.train()`.

The backend casts images to floating point and performs no pixel normalization.
Record the scaling chosen by the runner. The source contains no data loader
that establishes class order; the training or checkpoint receipt must establish
which column denotes stego. Output already passes through softmax.

The adapter exposes the existing values before softmax as `forward_logits`.
The reconstruction trainer applies cross entropy directly to these logits,
which preserves gradients for confidently wrong predictions and computes
validation loss without a probability floor. This method
adds no layers or parameters. Checkpoint receipts record the chosen pixel
policy, label map, trainer/data-reader hashes and runtime versions.

## Scope of the current artifact

The learned layers use random weights until training or a verified checkpoint
provides values. The two small NumPy arrays contain the upstream SRM filters.
The subtree includes no trained checkpoint or image data. A successful forward
pass establishes compatibility of the software and tensor interface. Detection
accuracy requires a separate experiment with frozen data, preprocessing,
label mapping and trained weights.

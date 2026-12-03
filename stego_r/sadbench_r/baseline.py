"""A small trained residual baseline for checking the image experiment path.

This reconstruction baseline uses residual histograms and ridge regression.
It has its own identifier; it is not an implementation of the paper's SRM+EC.
"""
from __future__ import annotations

import json
from pathlib import Path
import platform

import numpy as np
from PIL import __version__ as pillow_version

from .data import canonical, digest, read_jsonl, read_pixels, verify_bundle

FEATURE_SPEC = "four-residuals-clipped-histogram-17-plus-moments-v1"
PIXEL_POLICY = "Pillow-L-native-size-0-255"


def features(pixels) -> np.ndarray:
    x = np.asarray(pixels, dtype=np.float64)
    residuals = (np.diff(x, axis=1), np.diff(x, axis=0),
                 x[1:, 1:] - x[:-1, :-1],
                 x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1]
                 - x[1:-1, :-2] - x[1:-1, 2:])
    result = []
    for residual in residuals:
        quantized = np.clip(np.rint(residual), -8, 8).astype(np.int64) + 8
        hist = np.bincount(quantized.ravel(), minlength=17) / residual.size
        result.extend(hist.tolist())
        result.extend([float(np.mean(np.abs(residual))), float(np.std(residual)),
                       float(np.mean(residual * residual))])
    return np.asarray(result, dtype=np.float64)


def probability(raw):
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -40, 40)))


def fit(root: Path, out: Path, *, regularization=(0.1, 1.0, 10.0)) -> dict:
    verify_bundle(root)
    if not regularization or any(not np.isfinite(a) or a <= 0 for a in regularization):
        raise ValueError("ridge strengths must be finite and positive")
    arrays = {}
    hashes = {}
    for role in ("train", "validation"):
        input_bytes = (root / f"{role}.inputs.jsonl").read_bytes()
        label_bytes = (root / f"{role}.labels.jsonl").read_bytes()
        labels = {r["id"]: r["label"] for r in read_jsonl(label_bytes)}
        inputs = read_jsonl(input_bytes)
        if {r["id"] for r in inputs} != set(labels) or set(labels.values()) != {0, 1}:
            raise ValueError("training/validation coverage or class mismatch")
        arrays[role] = (np.stack([features(read_pixels(root, r)) for r in inputs]),
                        np.asarray([labels[r["id"]] for r in inputs], dtype=float))
        hashes[role] = {"inputs_sha256": digest(input_bytes), "labels_sha256": digest(label_bytes)}
    x, y = arrays["train"]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    train = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    val_x, val_y = arrays["validation"]
    val = np.column_stack(((val_x - mean) / scale, np.ones(len(val_x))))
    candidates = []
    best = None
    for alpha in regularization:
        penalty = np.eye(train.shape[1]) * float(alpha)
        penalty[-1, -1] = 0.0
        weights = np.linalg.solve(train.T @ train + penalty, train.T @ (2 * y - 1))
        brier = float(np.mean((probability(val @ weights) - val_y) ** 2))
        candidates.append({"alpha": float(alpha), "validation_brier": brier})
        if best is None or brier < best[0]:
            best = (brier, float(alpha), weights)
    record = {"schema": "sadbench-r-residual-1", "backend": "residual_ridge_v1",
              "feature_spec": FEATURE_SPEC, "pixel_policy": PIXEL_POLICY,
              "mean": mean.tolist(), "scale": scale.tolist(), "weights": best[2].tolist(),
              "alpha": best[1], "selection": "minimum_validation_brier",
              "candidates": candidates, "training_evidence": hashes,
              "training_examples": len(x), "validation_examples": len(val_x),
              "calibration_used": False, "test_used": False,
              "software": {"python": platform.python_version(), "numpy": np.__version__,
                           "pillow": pillow_version},
              "training_runner_sha256": digest(Path(__file__).read_bytes()),
              "data_reader_sha256": digest((Path(__file__).parent / "data.py").read_bytes()),
              "label_mapping": {"0": "clean", "1": "positive"}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(canonical(record))
    return record


class ResidualDetector:
    def __init__(self, path: Path):
        self.record = json.loads(path.read_bytes())
        if self.record.get("schema") != "sadbench-r-residual-1" or self.record.get("feature_spec") != FEATURE_SPEC:
            raise ValueError("unsupported residual model")
        if self.record.get("pixel_policy") != PIXEL_POLICY:
            raise ValueError("unsupported residual pixel policy")
        self.mean = np.asarray(self.record["mean"], dtype=float)
        self.scale = np.asarray(self.record["scale"], dtype=float)
        self.weights = np.asarray(self.record["weights"], dtype=float)
        if (self.mean.shape != (80,) or self.scale.shape != (80,) or self.weights.shape != (81,)
                or any(not np.all(np.isfinite(a)) for a in (self.mean, self.scale, self.weights))
                or np.any(self.scale <= 0)):
            raise ValueError("malformed residual checkpoint")

    def score(self, pixels) -> float:
        value = (features(pixels) - self.mean) / self.scale
        return float(probability(np.append(value, 1.0) @ self.weights))

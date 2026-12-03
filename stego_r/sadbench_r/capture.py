"""Run image detectors outside the sealed kernel with hashed input receipts."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
from PIL import __version__ as pillow_version

from .baseline import ResidualDetector
from .data import canonical, digest, jsonl, read_jsonl, read_pixels, verify_bundle

SEPNET_PIXEL_POLICY = "Pillow-L-center-crop-float32-div255"
SEPNET_LABEL_MAP = {"0": "cover", "1": "stego"}


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("install the pinned CPU torch dependency from requirements-sadbench-cpu.txt") from exc
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def _tensor(pixels, torch):
    # The public source leaves pixel normalization unspecified. This choice is
    # pinned in each checkpoint/receipt and is never claimed as SADBench's.
    return torch.from_numpy(np.array(pixels / 255.0, dtype=np.float32, copy=True))[None, None]


def train_sepnet(root: Path, out: Path, *, epochs=1, learning_rate=0.001,
                 seed=20261203, crop=64) -> dict:
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError("epochs must be an integer from 1 to 1000")
    if type(learning_rate) not in (float, int) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if type(crop) is not int or crop < 32 or crop % 32:
        raise ValueError("SepNet crop must be a positive multiple of 32")
    if out.exists() and any(out.iterdir()):
        raise ValueError("checkpoint directory must be empty")
    verify_bundle(root)
    torch = _torch()
    from .sepnet import build_model

    model = build_model(seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    roles, evidence = {}, {}
    for role in ("train", "validation"):
        input_bytes = (root / f"{role}.inputs.jsonl").read_bytes()
        labels_bytes = (root / f"{role}.labels.jsonl").read_bytes()
        inputs = read_jsonl(input_bytes)
        labels = {r["id"]: r["label"] for r in read_jsonl(labels_bytes)}
        if {r["id"] for r in inputs} != set(labels) or set(labels.values()) != {0, 1}:
            raise ValueError("training/validation coverage or class mismatch")
        roles[role] = [(item, labels[item["id"]]) for item in inputs]
        evidence[role] = {"inputs_sha256": digest(input_bytes), "labels_sha256": digest(labels_bytes)}
    best_loss, best_state, best_epoch = math.inf, None, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        # Fixed opaque-ID order is part of this minimal reconstruction protocol.
        for item, label in roles["train"]:
            pixels = read_pixels(root, item, crop=crop)
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits(_tensor(pixels, torch))
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([label], dtype=torch.long))
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for item, label in roles["validation"]:
                logits = model.forward_logits(_tensor(read_pixels(root, item, crop=crop), torch))
                validation_loss += float(torch.nn.functional.cross_entropy(
                    logits, torch.tensor([label], dtype=torch.long)))
        validation_loss /= len(roles["validation"])
        if not math.isfinite(validation_loss):
            raise ValueError("non-finite validation loss")
        history.append({"epoch": epoch, "train_nll": total / len(roles["train"]),
                        "validation_nll": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    buffer = io.BytesIO()
    torch.save(best_state, buffer)
    checkpoint = buffer.getvalue()
    out.mkdir(parents=True, exist_ok=True)
    (out / "weights.pt").write_bytes(checkpoint)
    record = {"schema": "sadbench-r-sepnet-checkpoint-1", "backend": "zhunet_sepnet",
              "checkpoint_sha256": digest(checkpoint), "training_evidence": evidence,
              "selection": "minimum_validation_nll", "best_epoch": best_epoch,
              "history": history, "seed": seed, "epochs": epochs, "learning_rate": learning_rate,
              "batch_size": 1, "crop": crop, "pixel_policy": SEPNET_PIXEL_POLICY,
              "label_map": dict(SEPNET_LABEL_MAP),
              "loss": "torch.nn.functional.cross_entropy_on_logits",
              "optimizer": "torch.optim.Adam-defaults", "training_order": "opaque-ID-order",
              "calibration_used": False, "test_used": False,
              "torch_version": str(torch.__version__), "numpy_version": np.__version__,
              "pillow_version": pillow_version, "python_version": platform.python_version(),
              "training_runner_sha256": digest(Path(__file__).read_bytes()),
              "data_reader_sha256": digest((Path(__file__).parent / "data.py").read_bytes()),
              "device": "cpu", "source_sha256": _sepnet_source_hashes()}
    (out / "model.json").write_bytes(canonical(record))
    (out / "timing.json").write_bytes(canonical({"training_and_validation_seconds": time.perf_counter() - started,
                                                "device": "cpu", "cpu_threads": 1}))
    return record


def _sepnet_source_hashes():
    folder = Path(__file__).parent / "sepnet"
    return {name: digest((folder / name).read_bytes()) for name in
            ("__init__.py", "model.py", "kernels_3_3.npy", "kernels_5_5.npy")}


def capture(root: Path, inputs_path: Path, out: Path, *, backend: str,
            model_path: Path, expected_model_sha: str, crop: int | None = None,
            untrained_smoke: bool = False) -> dict:
    """The inference path reads the blind input roster and image bytes only.

    Training/validation/calibration/test labels are absent from this function.
    Timing covers image read/hash/decode, preprocessing and one CPU forward pass.
    """
    if out.exists() and any(out.iterdir()):
        raise ValueError("capture output directory must be empty")
    inputs_bytes = inputs_path.read_bytes()
    inputs = read_jsonl(inputs_bytes)
    if len({x.get("id") for x in inputs}) != len(inputs):
        raise ValueError("duplicate detector input ID")
    raw_model = model_path.read_bytes()
    if digest(raw_model) != expected_model_sha:
        raise ValueError("model/checkpoint SHA-256 mismatch")
    torch = None
    if backend == "residual_ridge_v1":
        if crop is not None or untrained_smoke:
            raise ValueError("residual checkpoint fixes native-size input and trained state")
        detector = ResidualDetector(model_path)
        predict = detector.score
        model_record = detector.record
    elif backend == "zhunet_sepnet":
        torch = _torch()
        from .sepnet import build_model
        model_record = json.loads(raw_model)
        expected_schema = ("sadbench-r-untrained-sepnet-1" if untrained_smoke
                           else "sadbench-r-sepnet-checkpoint-1")
        if model_record.get("schema") != expected_schema:
            raise ValueError("untrained smoke requires an explicit untrained descriptor" if untrained_smoke
                             else "a trained SepNet checkpoint is required")
        if model_record.get("pixel_policy") != SEPNET_PIXEL_POLICY:
            raise ValueError("unsupported SepNet checkpoint pixel policy")
        if model_record.get("label_map") != SEPNET_LABEL_MAP:
            raise ValueError("unsupported SepNet checkpoint label map")
        if untrained_smoke:
            crop = model_record["crop"]
            model = build_model(seed=model_record["seed"])
        else:
            if model_record["source_sha256"] != _sepnet_source_hashes():
                raise ValueError("checkpoint model-source mismatch")
            if crop is not None and crop != model_record["crop"]:
                raise ValueError("capture crop differs from training")
            crop = model_record["crop"]
            weights = (model_path.parent / "weights.pt").read_bytes()
            if digest(weights) != model_record["checkpoint_sha256"]:
                raise ValueError("checkpoint weights hash mismatch")
            model = build_model(seed=model_record["seed"])
            model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True), strict=True)
        if type(crop) is not int or crop < 32 or crop % 32:
            raise ValueError("SepNet crop must be a multiple of 32")
        model.eval()
        def predict(pixels):
            with torch.inference_mode():
                return float(model(_tensor(pixels, torch))[0, 1])
    else:
        raise ValueError("unknown backend")
    # Use a synthetic fixed tensor for warmup, avoiding any held-out image.
    predict(np.zeros((crop or 64, crop or 64), dtype=np.float32))
    rows = []
    for item in inputs:
        started = time.perf_counter()
        value = predict(read_pixels(root, item, crop=crop))
        elapsed = (time.perf_counter() - started) * 1000.0
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("detector returned invalid probability")
        rows.append({"id": item["id"], "score": value, "latency_ms": elapsed})
    out.mkdir(parents=True, exist_ok=True)
    score_bytes = jsonl(rows)
    (out / "scores.jsonl").write_bytes(score_bytes)
    stable_scores = [{"id": r["id"], "score": r["score"]} for r in rows]
    receipt = {"schema": "sadbench-r-capture-1", "backend": backend,
               "inputs_sha256": digest(inputs_bytes), "model_sha256": digest(raw_model),
               "scores_sha256": digest(score_bytes), "predictions_sha256": digest(jsonl(stable_scores)),
               "count": len(rows), "all_inputs_completed": True,
               "artifact_bytes_verified": True, "labels_read": False,
               "untrained_smoke": untrained_smoke, "model_call": True, "network": False,
               "device": "cpu", "python_version": platform.python_version(),
               "numpy_version": np.__version__, "torch_version": str(torch.__version__) if torch else None,
               "pillow_version": pillow_version,
               "pixel_policy": model_record.get("pixel_policy"), "crop": crop,
               "source_sha256": _sepnet_source_hashes() if torch else {
                   "baseline.py": digest((Path(__file__).parent / "baseline.py").read_bytes())},
               "runner_sha256": digest(Path(__file__).read_bytes()),
               "data_reader_sha256": digest((Path(__file__).parent / "data.py").read_bytes()),
               "positive_class": "label 1; SepNet output column 1",
               "timing_scope": "per-image CPU read+hash+decode+preprocess+forward; one synthetic warmup",
               "cpu_threads": 1 if torch else "numpy-runtime-default"}
    (out / "receipt.json").write_bytes(canonical(receipt))
    return receipt

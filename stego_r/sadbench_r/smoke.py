"""Execute a small file-backed detector experiment with procedural images.

The positive class is an artificial noise perturbation with no embedded message.
The run validates the training/capture/scoring path, not real steganalysis power.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import baseline
from .capture import capture, train_sepnet
from .data import canonical, digest, jsonl, prepare, read_jsonl, verify_bundle


def fixtures(root: Path, seed: int = 20261203) -> bytes:
    if root.exists() and any(root.iterdir()):
        raise ValueError("fixture directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:64, :64]
    rows = []
    roster = [("procedural-a", p, n) for p, n in
              (("train", 16), ("validation", 8), ("calibration", 8), ("test", 8))]
    roster.append(("procedural-b", "test", 8))
    for domain, role, count in roster:
        for i in range(count):
            phase = rng.uniform(0, 6.28)
            base = 120 + 30 * np.sin(xx / rng.uniform(6, 12) + phase)
            base += 20 * np.cos(yy / rng.uniform(5, 10) + phase)
            base += rng.normal(0, 0.7 if domain == "procedural-a" else 2.0, (64, 64))
            source_id = f"{role}-{i}"
            for label in (0, 1):
                pixels = base.copy()
                if label:
                    pixels += rng.normal(0, 5.0 if domain == "procedural-a" else 1.0, pixels.shape)
                pixels = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
                name = f"{domain}-{source_id}-{label}.png"
                Image.fromarray(pixels).save(root / name, format="PNG", optimize=False)
                row = {"path": name, "dataset": domain, "source_id": source_id,
                       "partition": role, "label": label, "period": "synthetic-0"}
                if label:
                    row.update(method="procedural_noise", payload_type="no_payload_synthetic")
                rows.append(row)
    inventory = jsonl(rows)
    (root / "inventory.jsonl").write_bytes(inventory)
    return inventory


def score_capture(bundle: Path, capture_dir: Path, out: Path, *, target=0.01,
                  threshold=None, synthetic=False) -> dict:
    from stegobench.sadbench_defense import evaluate

    lock = verify_bundle(bundle)
    manifest = (bundle / "manifest.jsonl").read_bytes()
    scores = (capture_dir / "scores.jsonl").read_bytes()
    receipt = json.loads((capture_dir / "receipt.json").read_bytes())
    if receipt.get("inputs_sha256") != lock["files"]["inputs.jsonl"]:
        raise ValueError("capture roster differs from frozen evaluation inputs")
    if receipt.get("scores_sha256") != digest(scores):
        raise ValueError("captured scores changed after receipt")
    if receipt.get("all_inputs_completed") is not True or receipt.get("labels_read") is not False:
        raise ValueError("incomplete or unblinded capture receipt")
    result = evaluate(manifest, lock["files"]["manifest.jsonl"], scores, target,
                      synthetic=synthetic, threshold=threshold)
    result["capture_receipt_sha256"] = digest((capture_dir / "receipt.json").read_bytes())
    result["evidence_scope"] = "procedural_noise_pipeline_test" if synthetic else "externally_labeled_local_images"
    result["capture_backend"] = receipt["backend"]
    result["untrained_smoke"] = receipt["untrained_smoke"]
    result["capture_model_sha256"] = receipt["model_sha256"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(canonical(result))
    return result


def run(out: Path, *, with_sepnet=False) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError("smoke output directory must be empty")
    inventory = fixtures(out / "fixtures")
    bundle = out / "bundle"
    lock = prepare(out / "fixtures", inventory, bundle)
    residual_model = out / "residual.json"
    baseline.fit(bundle, residual_model)
    residual_dir = out / "residual_capture"
    capture(bundle, bundle / "inputs.jsonl", residual_dir, backend="residual_ridge_v1",
            model_path=residual_model, expected_model_sha=digest(residual_model.read_bytes()))
    result = score_capture(bundle, residual_dir, out / "residual_summary.json", synthetic=True)
    # Re-run the same trained model from opaque inputs. Wall-clock latency may
    # vary, so compare frozen probability vectors, with times reported separately.
    repeat = out / "residual_repeat"
    capture(bundle, bundle / "inputs.jsonl", repeat, backend="residual_ridge_v1",
            model_path=residual_model, expected_model_sha=digest(residual_model.read_bytes()))
    first = json.loads((residual_dir / "receipt.json").read_bytes())
    second = json.loads((repeat / "receipt.json").read_bytes())
    if first["predictions_sha256"] != second["predictions_sha256"]:
        raise AssertionError("detector probabilities changed on repeated capture")
    if result["test"]["n"] != 32 or result["test"]["positives"] != 16:
        raise AssertionError("held-out denominator changed")
    summary = {"schema": "sadbench-r-smoke-1", "synthetic": True,
               "evidence_scope": "training and inference on procedural 64x64 image pairs",
               "payload": "none; positive class is procedural noise",
               "split_counts": lock["split_counts"], "image_count": lock["artifact_count"],
               "manifest_sha256": lock["files"]["manifest.jsonl"],
               "residual_predictions_repeat_identical": True,
               "backends": {"residual_ridge_v1": result["test"]},
               "real_SADBench_images": 0, "network": False,
               "paper_reproduction": False}
    if with_sepnet:
        checkpoint = out / "sepnet_checkpoint"
        trained = train_sepnet(bundle, checkpoint, epochs=1, crop=64)
        capture_dir = out / "sepnet_capture"
        capture(bundle, bundle / "inputs.jsonl", capture_dir, backend="zhunet_sepnet",
                model_path=checkpoint / "model.json",
                expected_model_sha=digest((checkpoint / "model.json").read_bytes()))
        sepnet_result = score_capture(bundle, capture_dir, out / "sepnet_summary.json", synthetic=True)
        summary["backends"]["zhunet_sepnet"] = sepnet_result["test"]
        summary["sepnet_training"] = {"best_epoch": trained["best_epoch"],
                                      "history": trained["history"],
                                      "checkpoint_sha256": trained["checkpoint_sha256"]}
    (out / "run_summary.json").write_bytes(canonical(summary))
    return summary

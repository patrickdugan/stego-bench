"""Image-byte, role-split, and detector-boundary contracts for SADBench-R."""
from collections import Counter, defaultdict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from stego_r.sadbench_r import baseline
from stego_r.sadbench_r.capture import capture
from stego_r.sadbench_r.data import (
    alaska_inventory, contained, digest, div2k_cover_inventory,
    jsonl, prepare, read_jsonl, read_pixels, verify_bundle,
)


def image_inventory(root: Path):
    """Two source groups per role with distinct smooth/noisy image variants.

    These procedural images exercise supervised image I/O. Their positive label
    denotes a texture class for this instrument test; no payload is encoded.
    """
    root.mkdir(parents=True, exist_ok=True)
    records = []
    yy, xx = np.mgrid[:64, :64]
    for role_index, role in enumerate(("train", "validation", "calibration", "test")):
        for group_index in range(2):
            source_id = f"source-{role_index}-{group_index}"
            rng = np.random.default_rng(100 + role_index * 5 + group_index)
            smooth = 90 + xx * 0.3 + yy * 0.2 + rng.normal(0, 0.3, (64, 64))
            for label in (0, 1):
                pixels = smooth if label == 0 else smooth + rng.normal(0, 22, (64, 64))
                name = f"{source_id}-variant-{label}.png"
                Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8)).save(root / name)
                row = dict(path=name, dataset="procedural-texture", source_id=source_id,
                           partition=role, label=label)
                if label:
                    row.update(method="texture-test", payload_type="none-instrument-test")
                records.append(row)
    return records


def build_bundle(base: Path):
    raw = base / "raw"
    inventory = image_inventory(raw)
    bundle = base / "prepared"
    lock = prepare(raw, jsonl(inventory), bundle)
    return raw, inventory, bundle, lock


class ImagePreparationTests(unittest.TestCase):
    def test_hashes_roles_and_blind_input_roster(self):
        with tempfile.TemporaryDirectory() as td:
            raw, inventory, bundle, lock = build_bundle(Path(td))
            self.assertEqual(lock["artifact_count"], 16)
            self.assertEqual(lock["split_counts"],
                             {"calibration": 4, "test": 4, "train": 4, "validation": 4})
            self.assertTrue(lock["artifact_bytes_verified"])
            self.assertEqual(lock["inventory_sha256"], digest(jsonl(inventory)))
            self.assertEqual(verify_bundle(bundle), lock)
            for name, expected in lock["files"].items():
                self.assertEqual(digest((bundle / name).read_bytes()), expected)
            inputs = read_jsonl((bundle / "inputs.jsonl").read_bytes())
            labels = read_jsonl((bundle / "manifest.jsonl").read_bytes())
            self.assertEqual({r["id"] for r in inputs}, {r["id"] for r in labels})
            for row in inputs:
                self.assertEqual(set(row), {"id", "path", "artifact_sha256"})
                self.assertEqual(len(row["id"]), 64)
                self.assertEqual(row["path"], f"images/{row['artifact_sha256']}.img")
                self.assertEqual(digest((bundle / row["path"]).read_bytes()), row["artifact_sha256"])
                self.assertEqual(read_pixels(bundle, row).shape, (64, 64))
                with self.assertRaisesRegex(ValueError, "omit labels"):
                    read_pixels(bundle, {**row, "label": 0})
            self.assertEqual({r["split"] for r in labels}, {"calibration", "test"})

    def test_validation_reservation_keeps_all_cover_variants_together(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            inventory = image_inventory(raw)
            for row in inventory:
                if row["partition"] == "calibration":
                    row["partition"] = "validation"
            bundle = Path(td) / "prepared"
            lock = prepare(raw, jsonl(inventory), bundle, seed=17)
            self.assertEqual(lock["calibration_groups_reserved"], 2)
            records = read_jsonl((bundle / "inventory.lock.jsonl").read_bytes())
            roles = defaultdict(set)
            for row in records:
                roles[row["group"]].add(row["partition"])
                if row["partition"] == "calibration":
                    self.assertEqual(row["source_partition"], "validation")
            self.assertTrue(all(len(partitions) == 1 for partitions in roles.values()))
            second = Path(td) / "repeat"
            self.assertEqual(prepare(raw, jsonl(inventory), second, seed=17), lock)
            self.assertEqual((bundle / "manifest.jsonl").read_bytes(),
                             (second / "manifest.jsonl").read_bytes())

    def test_group_partition_leakage_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            inventory = image_inventory(raw)
            # These two variants originate from one cover but claim two roles.
            inventory[1]["partition"] = "test"
            out = Path(td) / "bad"
            with self.assertRaisesRegex(ValueError, "variants cross source partitions"):
                prepare(raw, jsonl(inventory), out)
            self.assertFalse(out.exists())

    def test_duplicate_group_cannot_bridge_partitions(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            inventory = image_inventory(raw)
            for row in (inventory[0], inventory[1], inventory[4], inventory[5]):
                row["duplicate_group"] = "same-near-duplicate-source"
            with self.assertRaisesRegex(ValueError, "group crosses"):
                prepare(raw, jsonl(inventory), Path(td) / "bad")

    def test_source_variants_require_consistent_duplicate_group(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            inventory = image_inventory(raw)
            cases = (
                ({"duplicate_group": "cluster-a"}, {"duplicate_group": "cluster-b"}),
                ({"duplicate_group": "cluster-a"}, {}),
                ({"duplicate_group": "cluster-a"}, {"duplicate_group": None}),
                ({}, {"duplicate_group": "cluster-a"}),
                ({"duplicate_group": None}, {"duplicate_group": "cluster-a"}),
            )
            for index, (cover_metadata, variant_metadata) in enumerate(cases):
                changed = deepcopy(inventory)
                changed[0].update(cover_metadata)
                changed[1].update(variant_metadata)
                out = Path(td) / f"inconsistent-{index}"
                with self.subTest(cover=cover_metadata, variant=variant_metadata):
                    with self.assertRaisesRegex(ValueError, "variants disagree on duplicate_group"):
                        prepare(raw, jsonl(changed), out)
                    self.assertFalse(out.exists())

    def test_duplicate_path_and_duplicate_image_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            inventory = image_inventory(raw)
            duplicate_path = deepcopy(inventory)
            duplicate_path[1]["path"] = duplicate_path[0]["path"]
            with self.assertRaisesRegex(ValueError, "duplicate input file"):
                prepare(raw, jsonl(duplicate_path), Path(td) / "bad-path")
            duplicate_file = raw / "same-bytes.png"
            duplicate_file.write_bytes((raw / inventory[0]["path"]).read_bytes())
            duplicate_bytes = deepcopy(inventory)
            duplicate_bytes[1]["path"] = duplicate_file.name
            with self.assertRaisesRegex(ValueError, "duplicate image bytes"):
                prepare(raw, jsonl(duplicate_bytes), Path(td) / "bad-bytes")

    def test_separately_encoded_identical_rgb_pixels_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            inventory = image_inventory(raw)
            original = raw / inventory[0]["path"]
            with Image.open(original) as image:
                reference = np.asarray(image.convert("RGB"))
                copies = (("metadata-copy.png", image.copy()),
                          ("rgb-copy.png", image.convert("RGB")))
            metadata = PngInfo()
            metadata.add_text("instrument", "same pixels in another PNG encoding")
            for index, (name, image) in enumerate(copies):
                path = raw / name
                image.save(path, pnginfo=metadata, compress_level=0)
                self.assertNotEqual(original.read_bytes(), path.read_bytes())
                with Image.open(path) as decoded:
                    np.testing.assert_array_equal(reference, np.asarray(decoded.convert("RGB")))
                changed = deepcopy(inventory)
                changed[1]["path"] = name
                out = Path(td) / f"duplicate-pixels-{index}"
                with self.subTest(encoding=name):
                    with self.assertRaisesRegex(ValueError, "duplicate decoded pixels"):
                        prepare(raw, jsonl(changed), out)
                    self.assertFalse(out.exists())

    def test_path_escape_absolute_path_and_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            raw = base / "raw"
            inventory = image_inventory(raw)
            outside = base / "outside.png"
            outside.write_bytes((raw / inventory[0]["path"]).read_bytes())
            for path in ("../outside.png", str(outside.resolve())):
                changed = deepcopy(inventory)
                changed[0]["path"] = path
                with self.subTest(path=path), self.assertRaises(ValueError):
                    prepare(raw, jsonl(changed), base / "bad")
            link = raw / "external.png"
            try:
                link.symlink_to(outside)
            except (NotImplementedError, OSError):
                return
            with self.assertRaisesRegex(ValueError, "escapes"):
                contained(raw, link.name)

    def test_bundle_roster_tamper_and_pixels_tamper_are_detected(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, bundle, _ = build_bundle(Path(td))
            manifest = bundle / "manifest.jsonl"
            original = manifest.read_bytes()
            manifest.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "bundle file hash mismatch"):
                verify_bundle(bundle)
            manifest.write_bytes(original)
            row = read_jsonl((bundle / "inputs.jsonl").read_bytes())[0]
            image = bundle / row["path"]
            image.write_bytes(image.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "image-byte hash mismatch"):
                read_pixels(bundle, row)

    def test_crop_policy_requires_explicit_fitting_crop(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, bundle, _ = build_bundle(Path(td))
            row = read_jsonl((bundle / "inputs.jsonl").read_bytes())[0]
            original = read_pixels(bundle, row)
            np.testing.assert_array_equal(read_pixels(bundle, row, crop=32), original[16:48, 16:48])
            for crop in (128, 15, True):
                with self.subTest(crop=crop), self.assertRaises(ValueError):
                    read_pixels(bundle, row, crop=crop)

    def test_alaska_sample_counts_original_cover_groups(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Inventory adapter performs file pairing only. No image decode is
            # needed to verify the 7:1:2 protocol and source grouping contract.
            for directory in ("Cover", "JMiPOD", "UERD"):
                (root / directory).mkdir()
                for index in range(24):
                    (root / directory / f"{index:05d}.jpg").write_bytes(b"inventory-only")
            rows = alaska_inventory(root, methods=["JMiPOD", "UERD"], count=20, seed=10)
            self.assertEqual(len(rows), 60)
            by_source = defaultdict(list)
            for row in rows:
                by_source[row["source_id"]].append(row)
            self.assertEqual(len(by_source), 20)
            counts = Counter()
            for variants in by_source.values():
                self.assertEqual(len({r["partition"] for r in variants}), 1)
                self.assertEqual(sorted(r["label"] for r in variants), [0, 1, 1])
                counts[variants[0]["partition"]] += 1
                self.assertEqual({r["payload_type"] for r in variants if r["label"]}, {"random_bits"})
            self.assertEqual(counts, {"train": 14, "validation": 2, "test": 4})
            self.assertEqual(rows, alaska_inventory(root, methods=["JMiPOD", "UERD"], count=20, seed=10))
            selected_stego = next(r for r in rows if r["label"])
            (root / selected_stego["path"]).unlink()
            with self.assertRaisesRegex(ValueError, "missing paired"):
                alaska_inventory(root, methods=["JMiPOD", "UERD"], count=20, seed=10)

    def test_div2k_preserves_official_folders_and_missing_test_partition(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for folder, names in (("DIV2K_train_HR", ("0001", "0002")),
                                  ("DIV2K_valid_HR", ("0801", "0802"))):
                (root / folder).mkdir()
                for name in names:
                    (root / folder / f"{name}.png").write_bytes(b"inventory-only")
            rows = div2k_cover_inventory(root)
            self.assertEqual(Counter(r["partition"] for r in rows), {"train": 2, "validation": 2})
            self.assertTrue(all(r["label"] == 0 for r in rows))
            self.assertTrue(all("method" not in r and "payload_type" not in r for r in rows))
            self.assertEqual({r["source_id"] for r in rows}, {"0001", "0002", "0801", "0802"})
            (root / "DIV2K_test_HR").mkdir()
            (root / "DIV2K_test_HR" / "0901.png").write_bytes(b"inventory-only")
            extended = div2k_cover_inventory(root)
            self.assertEqual(sum(r["partition"] == "test" for r in extended), 1)


class ResidualDetectorBoundaryTests(unittest.TestCase):
    def test_fit_selects_on_validation_and_ignores_held_out_labels(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            raw, inventory, bundle, _ = build_bundle(base)
            model = base / "model.json"
            record = baseline.fit(bundle, model, regularization=(0.1, 10.0))
            best = min(record["candidates"], key=lambda r: r["validation_brier"])
            self.assertEqual(record["alpha"], best["alpha"])
            self.assertEqual(record["selection"], "minimum_validation_brier")
            self.assertEqual(record["training_examples"], 4)
            self.assertEqual(record["validation_examples"], 4)
            self.assertEqual(set(record["training_evidence"]), {"train", "validation"})
            self.assertFalse(record["calibration_used"])
            self.assertFalse(record["test_used"])
            changed = deepcopy(inventory)
            for row in changed:
                if row["partition"] in ("calibration", "test"):
                    row["label"] = 1 - row["label"]
                    if row["label"]:
                        row.update(method="deliberately-swapped", payload_type="instrument-test")
                    else:
                        row.pop("method")
                        row.pop("payload_type")
            alternate = base / "swapped-heldout"
            prepare(raw, jsonl(changed), alternate)
            repeat = base / "model-repeat.json"
            baseline.fit(alternate, repeat, regularization=(0.1, 10.0))
            self.assertEqual(model.read_bytes(), repeat.read_bytes())

    def test_capture_reads_blind_pixels_and_ignores_all_labels(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _, _, bundle, _ = build_bundle(base)
            model = base / "model.json"
            baseline.fit(bundle, model, regularization=(1.0,))
            model_sha = digest(model.read_bytes())
            first = capture(bundle, bundle / "inputs.jsonl", base / "first",
                            backend="residual_ridge_v1", model_path=model,
                            expected_model_sha=model_sha)
            # Invalid labels expose any attempted read/parse in the inference
            # path. Capture gets only its already prepared blind input roster.
            for path in bundle.glob("*.labels.jsonl"):
                path.write_bytes(b"deliberately unreadable labels")
            (bundle / "manifest.jsonl").write_bytes(b"deliberately unreadable manifest")
            second = capture(bundle, bundle / "inputs.jsonl", base / "second",
                             backend="residual_ridge_v1", model_path=model,
                             expected_model_sha=model_sha)
            self.assertEqual(first["predictions_sha256"], second["predictions_sha256"])
            self.assertEqual(first["count"], 8)
            self.assertFalse(first["labels_read"])
            self.assertTrue(first["all_inputs_completed"])
            self.assertTrue(first["artifact_bytes_verified"])
            scores = read_jsonl((base / "first" / "scores.jsonl").read_bytes())
            self.assertTrue(all(set(r) == {"id", "score", "latency_ms"} for r in scores))
            self.assertTrue(all(0 <= r["score"] <= 1 and r["latency_ms"] >= 0 for r in scores))
            self.assertEqual(first["scores_sha256"], digest((base / "first" / "scores.jsonl").read_bytes()))

    def test_capture_rejects_model_and_image_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _, _, bundle, _ = build_bundle(base)
            model = base / "model.json"
            baseline.fit(bundle, model, regularization=(1.0,))
            model_sha = digest(model.read_bytes())
            original_model = model.read_bytes()
            model.write_bytes(original_model + b"\n")
            with self.assertRaisesRegex(ValueError, "model/checkpoint SHA-256 mismatch"):
                capture(bundle, bundle / "inputs.jsonl", base / "bad-model",
                        backend="residual_ridge_v1", model_path=model, expected_model_sha=model_sha)
            model.write_bytes(original_model)
            first_item = read_jsonl((bundle / "inputs.jsonl").read_bytes())[0]
            image_path = bundle / first_item["path"]
            image_path.write_bytes(image_path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "image-byte hash mismatch"):
                capture(bundle, bundle / "inputs.jsonl", base / "bad-image",
                        backend="residual_ridge_v1", model_path=model, expected_model_sha=model_sha)
            self.assertFalse((base / "bad-image").exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU torch is not installed")
class SepNetForwardTests(unittest.TestCase):
    def test_pinned_model_forward_is_finite_and_seeded(self):
        import torch
        from stego_r.sadbench_r.sepnet import build_model

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            before = torch.get_rng_state().clone()
            model = build_model(seed=19)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertFalse(model.training)
            pixels = torch.linspace(0, 1, 64 * 64).reshape(1, 1, 64, 64)
            with torch.inference_mode():
                logits = model.forward_logits(pixels)
                scores = model(pixels)
                repeat = build_model(seed=19)(pixels)
            self.assertEqual(tuple(scores.shape), (1, 2))
            self.assertTrue(torch.isfinite(scores).all().item())
            self.assertTrue(((scores >= 0) & (scores <= 1)).all().item())
            self.assertTrue(torch.allclose(scores.sum(dim=1), torch.ones(1)))
            self.assertTrue(torch.equal(scores, repeat))
            self.assertTrue(torch.equal(scores, torch.softmax(logits, dim=1)))
            self.assertEqual(len(model.state_dict()), 54)
        finally:
            torch.set_num_threads(old_threads)

    def test_extreme_logits_keep_training_gradient_and_uncapped_validation_loss(self):
        import torch
        from stego_r.sadbench_r.capture import train_sepnet

        class ExtremeDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([[40.0, 0.0]]))

            def forward_logits(self, images):
                return self.logits.expand(images.shape[0], -1)

            def forward(self, images):
                return torch.softmax(self.forward_logits(images), dim=1)

        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                _, _, bundle, _ = build_bundle(base)
                checkpoint = base / "checkpoint"
                detector = ExtremeDetector()
                with patch("stego_r.sadbench_r.sepnet.build_model", return_value=detector):
                    record = train_sepnet(bundle, checkpoint, epochs=1, learning_rate=0.001)

                # A probability-floor loss gives zero gradient at this starting
                # margin and caps balanced validation NLL near 13.816.
                self.assertLess(float(detector.logits[0, 0].detach()), 40.0)
                self.assertGreater(float(detector.logits[0, 1].detach()), 0.0)
                self.assertGreater(record["history"][0]["train_nll"], 15.0)
                self.assertGreater(record["history"][0]["validation_nll"], 15.0)
                expected_nll = torch.nn.functional.cross_entropy(
                    detector.logits.detach().expand(2, -1), torch.tensor([0, 1]))
                self.assertAlmostEqual(record["history"][0]["validation_nll"], float(expected_nll), places=5)
                self.assertEqual(record["best_epoch"], 1)
                self.assertEqual(record["label_map"], {"0": "cover", "1": "stego"})
                self.assertEqual(record["loss"], "torch.nn.functional.cross_entropy_on_logits")
                source_root = Path(__file__).resolve().parents[1] / "stego_r" / "sadbench_r"
                self.assertEqual(record["training_runner_sha256"], digest((source_root / "capture.py").read_bytes()))
                self.assertEqual(record["data_reader_sha256"], digest((source_root / "data.py").read_bytes()))
                for name in ("python_version", "pillow_version", "numpy_version", "torch_version"):
                    self.assertTrue(record[name])

                for field, value, message in (
                    ("pixel_policy", "different-normalization", "pixel policy"),
                    ("label_map", {"0": "stego", "1": "cover"}, "label map"),
                ):
                    descriptor = checkpoint / f"bad-{field}.json"
                    descriptor.write_text(json.dumps({**record, field: value}))
                    rejected_out = base / f"rejected-{field}"
                    with self.assertRaisesRegex(ValueError, message):
                        capture(bundle, bundle / "inputs.jsonl", rejected_out,
                                backend="zhunet_sepnet", model_path=descriptor,
                                expected_model_sha=digest(descriptor.read_bytes()))
                    self.assertFalse(rejected_out.exists())
        finally:
            torch.set_num_threads(old_threads)
            torch.use_deterministic_algorithms(old_deterministic)


if __name__ == "__main__":
    unittest.main()

"""Prepare auditable, grouped local image inputs for SADBench-R.

Imports existing labels. All variants of an original cover share a source_id.
No dataset download, image embedding, or payload extraction happens here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

PARTITIONS = {"train", "validation", "calibration", "test"}
REQUIRED = {"path", "dataset", "source_id", "partition", "label"}
OPTIONAL = {"method", "payload_type", "period", "duplicate_group"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def jsonl(rows) -> bytes:
    return b"".join(canonical(row) for row in rows)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_jsonl(data: bytes) -> list[dict]:
    rows = [json.loads(line, object_pairs_hook=_unique) for line in
            data.decode("utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("expected a nonempty JSONL object roster")
    return rows


def contained(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("an input path must be relative to its declared root")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("input path escapes its declared root")
    if not path.is_file():
        raise ValueError(f"missing local image: {relative}")
    return path


def image_metadata(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in {"JPEG", "PNG", "PPM", "BMP", "TIFF", "WEBP"}:
            raise ValueError("unsupported image format")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated/multi-frame images require an explicit protocol")
        image.load()
        width, height = image.size
        if width < 16 or height < 16:
            raise ValueError("image is too small for the declared residual detector")
        return {"format": image.format, "mode": image.mode,
                "width": width, "height": height,
                "rgb_pixels_sha256": digest(canonical([width, height, "RGB"]) + image.convert("RGB").tobytes())}


def alaska_inventory(root: Path, *, methods: list[str], count: int = 7200,
                     seed: int = 20261203) -> list[dict]:
    """Index the competition's Cover/<file>, <method>/<file> pairs.

    These are the competition's random-bit methods, separate from SADBench's
    image/text generators. Count measures original covers, not total rows.
    """
    known = {"JMiPOD", "JUNIWARD", "UERD"}
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= known:
        raise ValueError("choose distinct ALASKA methods: JMiPOD, JUNIWARD, UERD")
    cover_dir = root / "Cover"
    files = sorted(p for p in cover_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if type(count) is not int or count < 10 or len(files) < count:
        raise ValueError("ALASKA sample needs at least ten and enough local covers")
    files.sort(key=lambda p: digest(f"alaska:{seed}:{p.name}".encode()))
    selected = files[:count]
    n_train, n_val = 7 * count // 10, count // 10
    rows = []
    for index, cover in enumerate(selected):
        partition = "train" if index < n_train else (
            "validation" if index < n_train + n_val else "test")
        for folder in ["Cover", *methods]:
            path = root / folder / cover.name
            if not path.is_file():
                raise ValueError(f"missing paired ALASKA image: {folder}/{cover.name}")
            row = {"path": f"{folder}/{cover.name}", "dataset": "ALASKA2",
                   "source_id": cover.name, "partition": partition,
                   "label": int(folder != "Cover")}
            if row["label"]:
                row.update(method=folder, payload_type="random_bits")
            rows.append(row)
    return rows


def div2k_cover_inventory(root: Path) -> list[dict]:
    """Preserve official public HR folders and their source partitions.

    Cover-only records cannot by themselves run a detection experiment. Add
    externally labeled variants with the same dataset/source_id/partition.
    """
    rows = []
    for folder, partition in (("DIV2K_train_HR", "train"),
                              ("DIV2K_valid_HR", "validation"),
                              ("DIV2K_test_HR", "test")):
        directory = root / folder
        if directory.is_dir():
            for path in sorted(directory.glob("*.png")):
                rows.append({"path": f"{folder}/{path.name}", "dataset": "DIV2K",
                             "source_id": path.stem, "partition": partition, "label": 0})
    if not rows:
        raise ValueError("no official DIV2K HR folder found")
    return rows


def prepare(root: Path, inventory_bytes: bytes, out: Path, *, seed: int = 20261203,
            split_validation: bool = True) -> dict:
    """Copy verified images into opaque paths and separate labels by role.

    Existing calibration partitions are honored. Otherwise a deterministic
    half of validation groups becomes calibration, recorded as our choice.
    """
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be empty")
    rows = read_jsonl(inventory_bytes)
    groups, source_groups, seen_paths, source_paths, source_partitions = {}, {}, set(), {}, {}
    seen_pixels = set()
    prepared = []
    # Validate all sources before writing output. Decode every actual byte stream.
    for row in rows:
        if not REQUIRED <= set(row) or not set(row) <= REQUIRED | OPTIONAL:
            raise ValueError("invalid inventory fields")
        for key in ("path", "dataset", "source_id", "partition"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"invalid {key}")
        if row["partition"] not in PARTITIONS or type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError("invalid source partition/label")
        if row["label"] == 1:
            if any(not isinstance(row.get(k), str) or not row[k]
                   for k in ("method", "payload_type")):
                raise ValueError("positive rows require method and payload_type")
        elif "method" in row or "payload_type" in row:
            raise ValueError("clean controls must omit method and payload_type")
        period = row.get("period", "source-release")
        if not isinstance(period, str) or not period:
            raise ValueError("invalid period")
        source = (row["dataset"], row["source_id"])
        partition = row["partition"]
        if source_partitions.setdefault(source, partition) != partition:
            raise ValueError("original-cover variants cross source partitions")
        duplicate_key = row.get("duplicate_group")
        if duplicate_key is not None:
            if not isinstance(duplicate_key, str) or not duplicate_key:
                raise ValueError("invalid duplicate_group")
            group = digest(canonical(["duplicate", duplicate_key]))
        else:
            group = digest(canonical(["original", *source]))
        if source_groups.setdefault(source, group) != group:
            raise ValueError("original-cover variants disagree on duplicate_group")
        if groups.setdefault(group, (row["dataset"], partition, period)) != (row["dataset"], partition, period):
            raise ValueError("source/duplicate group crosses dataset, partition, or period")
        path = contained(root, row["path"])
        if path in seen_paths:
            raise ValueError("duplicate input file in inventory")
        seen_paths.add(path)
        data = path.read_bytes()
        h = digest(data)
        if h in source_paths:
            raise ValueError("duplicate image bytes; deduplicate the inventory")
        meta = image_metadata(data)
        if meta["rgb_pixels_sha256"] in seen_pixels:
            raise ValueError("duplicate decoded pixels; deduplicate image variants/metadata copies")
        seen_pixels.add(meta["rgb_pixels_sha256"])
        source_paths[h] = row["path"]
        item = {**row, "period": period, "group": group,
                "artifact_sha256": h, "image": meta,
                "id": digest(canonical(["sadbench-r", seed, h]))}
        prepared.append(item)
        del data
    by_dataset = defaultdict(set)
    for row in prepared:
        if row["partition"] == "validation":
            by_dataset[row["dataset"]].add(row["group"])
    explicit_cal = {row["dataset"] for row in prepared if row["partition"] == "calibration"}
    calibration_groups = set()
    if split_validation:
        for dataset, candidates in sorted(by_dataset.items()):
            if dataset in explicit_cal:
                continue
            if len(candidates) < 2:
                raise ValueError("need two validation groups to reserve calibration")
            ordered = sorted(candidates, key=lambda x: digest(canonical([seed, x])))
            calibration_groups.update(ordered[:len(ordered) // 2])
    for row in prepared:
        row["source_partition"] = row["partition"]
        if row["group"] in calibration_groups:
            row["partition"] = "calibration"
    counts = Counter(row["partition"] for row in prepared)
    if not all(counts[p] for p in PARTITIONS):
        raise ValueError("train, validation, calibration, and test inputs required; preserve or explicitly assign source roles")
    for partition in PARTITIONS:
        if {r["label"] for r in prepared if r["partition"] == partition} != {0, 1}:
            raise ValueError(f"{partition} requires both clean and positive labels")
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir()
    # Keep only one encoded image in memory. Re-resolve each source and check
    # its bytes again because files can change after the validation pass.
    for h, relative in sorted(source_paths.items()):
        data = contained(root, relative).read_bytes()
        if digest(data) != h:
            raise ValueError(f"source image changed after validation: {relative}")
        (out / "images" / f"{h}.img").write_bytes(data)
        del data
    files = {}
    for partition in sorted(PARTITIONS):
        selected = sorted((r for r in prepared if r["partition"] == partition), key=lambda r: r["id"])
        inputs = [{"id": r["id"], "path": f"images/{r['artifact_sha256']}.img",
                   "artifact_sha256": r["artifact_sha256"]} for r in selected]
        labels = []
        for r in selected:
            item = {"id": r["id"], "group": r["group"], "domain": r["dataset"],
                    "period": r["period"], "split": partition, "label": r["label"],
                    "artifact_sha256": r["artifact_sha256"]}
            if r["label"]:
                item.update(method=r["method"], payload_type=r["payload_type"])
            labels.append(item)
        files[f"{partition}.inputs.jsonl"] = jsonl(inputs)
        files[f"{partition}.labels.jsonl"] = jsonl(labels)
    files["manifest.jsonl"] = files["calibration.labels.jsonl"] + files["test.labels.jsonl"]
    files["inputs.jsonl"] = files["calibration.inputs.jsonl"] + files["test.inputs.jsonl"]
    files["inventory.lock.jsonl"] = jsonl(sorted(prepared, key=lambda r: r["id"]))
    for name, data in files.items():
        (out / name).write_bytes(data)
    lock = {"schema": "sadbench-r-bundle-1", "inventory_sha256": digest(inventory_bytes),
            "files": {name: digest(data) for name, data in sorted(files.items())},
            "split_counts": dict(sorted(counts.items())), "seed": seed,
            "calibration_policy": "explicit_or_half_of_validation_groups" if split_validation else "explicit",
            "calibration_groups_reserved": len(calibration_groups),
            "artifact_count": len(source_paths), "artifact_bytes_verified": True,
            "model_call": False, "network": False,
            "original_partitions_preserved_in": "inventory.lock.jsonl",
            "detector_view": "opaque ID, relative image path, byte SHA-256"}
    # The bundle marker appears only after every image and roster is written.
    # A failed copy or write can leave partial files, but never a usable bundle.
    marker = out / ".bundle.json.tmp"
    marker.write_bytes(canonical(lock))
    marker.replace(out / "bundle.json")
    return lock


def verify_bundle(root: Path) -> dict:
    lock = json.loads((root / "bundle.json").read_bytes())
    if lock.get("schema") != "sadbench-r-bundle-1":
        raise ValueError("unsupported prepared bundle")
    for name, expected in lock["files"].items():
        if digest(contained(root, name).read_bytes()) != expected:
            raise ValueError(f"bundle file hash mismatch: {name}")
    return lock


def read_pixels(root: Path, item: dict, *, mode="L", crop: int | None = None):
    """Decode actual hashed bytes; preserve pixels except declared L conversion/crop."""
    import numpy as np

    if set(item) != {"id", "path", "artifact_sha256"}:
        raise ValueError("detector inputs must omit labels and source metadata")
    data = contained(root, item["path"]).read_bytes()
    if digest(data) != item["artifact_sha256"]:
        raise ValueError("image-byte hash mismatch")
    image_metadata(data)
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert(mode)
        if crop is not None:
            if type(crop) is not int or crop < 16 or min(image.size) < crop:
                raise ValueError("crop must fit; implicit resizing is prohibited")
            x, y = (image.width - crop) // 2, (image.height - crop) // 2
            image = image.crop((x, y, x + crop, y + crop))
        return np.asarray(image, dtype=np.float32)

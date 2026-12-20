#!/usr/bin/env python3
"""Build a reproducible, source-aware YOLO pool from OBSEA + DEEPECOMAR.

This script never edits either source dataset. It creates a new processed dataset,
normalizes reviewed label variants, records every source annotation, and keeps
recording groups together when assigning train/val/test splits.

Default paths are relative to the BalikPusula project root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - actionable CLI error
    raise SystemExit("Pillow is required. Install it with: python -m pip install Pillow") from exc

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Labels that describe non-fish objects or image artefacts, not fish.
NON_FISH_LABELS = {
    "asteroidea",
    "chrysaora hysoscella",
    "cranc",
    "delphinus (dead)",
    "diver",
    "gateropodae",
    "gastropodae",
    "octopus vulgaris",
    "posidonia oceanica (shot)",
    "rhizostoma pulmo",
    "taca",
}

# Labels that are fish, but not reliably identified to species. These are
# retained as a separate catch-all detector class, never merged into a species.
GENERIC_FISH_LABELS = {
    "afish poly",
    "d.sp-",
    "unknown",
    "unknown sp",
    "apogon sp.",
    "diplodus sp-",
    "mugilidae prob chelon",
    "mullus sp-",
    "sphyraena sp-",
    "symphodus sp-",
    "labrid unid-",
    "sparidae",
    "myliobatidae",
    "scorpaena sp",
    # This label appears misspelled in the source and is not silently
    # corrected to a species name without taxonomic verification.
    "pomatous salator",
}

# The DEEPECOMAR "small" class is not a taxon and its boxes were extremely
# small in the prior quality audit. Exclude it from this species-oriented pool.
EXCLUDED_SMALL_LABELS = {"small"}

# Explicitly reviewed accepted-name spelling alias across the two datasets.
SCIENTIFIC_ALIASES = {
    "seriola dumerilii": "Seriola dumerili",
    "d.puntazzo": "Diplodus puntazzo",
    "d.sargus": "Diplodus sargus",
    "d.vulgaris": "Diplodus vulgaris",
}

VARIANT_SUFFIX_RE = re.compile(r"\s+\((?:night|back|alev\.|m|f)\)$", re.IGNORECASE)
ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-f]+$", re.IGNORECASE)
FRAME_RE = re.compile(r"_frame[_-]?\d+", re.IGNORECASE)


def parse_deepecomar_names(yaml_path: Path) -> list[str]:
    text = yaml_path.read_text(encoding="utf-8")
    match = re.search(r"(?ms)^names:\s*\[(.*?)\]\s*(?=^roboflow:|\Z)", text)
    if not match:
        raise ValueError(f"Could not parse the 'names: [...]' list in {yaml_path}")
    names = [re.sub(r"\s+", " ", item.strip().strip("'\"")) for item in match.group(1).replace("\n", " ").split(",")]
    if not names or any(not name for name in names):
        raise ValueError(f"Invalid or empty class name in {yaml_path}")
    return names


def normalize_label(label: str) -> tuple[str, str | None]:
    """Return normalized base label and removed variant suffix (for metadata)."""
    value = re.sub(r"\s+", " ", label.strip())
    removed: list[str] = []
    while True:
        m = VARIANT_SUFFIX_RE.search(value)
        if not m:
            break
        removed.insert(0, m.group(0).strip())
        value = value[: m.start()].strip()
    suffix = ";".join(removed) if removed else None
    return value, suffix


def map_source_label(label: str) -> tuple[str | None, str, str | None]:
    """Return (canonical class or None, action, note)."""
    base, suffix = normalize_label(label)
    key = base.casefold()

    if key in NON_FISH_LABELS:
        return None, "exclude_non_fish_or_artifact", "Not a fish species/object for this fish detector."
    if key in EXCLUDED_SMALL_LABELS:
        return None, "exclude_small_object_class", "Source class is non-taxonomic and boxes were too small in the quality audit."
    if key in GENERIC_FISH_LABELS:
        return "unidentified_fish", "map_generic_fish", "Fish is present but source label is not a verified species-level identification."

    canonical = SCIENTIFIC_ALIASES.get(key, base)
    if canonical != base:
        note = "Reviewed accepted-name spelling alias; original source label is retained in annotation manifest."
        return canonical, "map_reviewed_alias", note

    if suffix:
        return base, "merge_variant_into_species", f"Variant suffix retained in annotation metadata: {suffix}"
    return base, "keep_species", None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def source_group_key(source: str, image_path: Path) -> str:
    stem = image_path.stem
    if source == "OBSEA":
        # OBSEA names generally encode timestamp and camera. Keep all frames
        # from the same calendar day and camera together.
        m = re.match(r"^(\d{8})-\d{6}-(.+)$", stem)
        if m:
            tail = FRAME_RE.sub("", m.group(2)).strip("_- ")
            return f"{m.group(1)}__{tail or 'unknown_source'}"
        m = re.match(r"^(\d{4}-\d{2}-\d{2})_(.+)$", stem)
        if m:
            tail = FRAME_RE.sub("", m.group(2)).strip("_- ")
            return f"{m.group(1)}__{tail or 'unknown_source'}"
        return FRAME_RE.sub("", stem)

    # Roboflow/DEEPECOMAR filenames contain a generated .rf.<hash> suffix.
    clean = ROBOFLOW_HASH_RE.sub("", stem)
    m = FRAME_RE.search(clean)
    if m:
        return clean[: m.start()].strip("_- ") or clean
    return clean


def stable_bucket(key: str, seed: int) -> int:
    token = f"{seed}:{key}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:12], 16) % 100


def split_priority(split: str) -> int:
    return {"train": 0, "val": 1, "test": 2}.get(split, 3)


def read_yolo_annotations(
    label_path: Path,
    class_names: list[str],
    image_width: int,
    image_height: int,
) -> tuple[list[dict[str, Any]], Counter, int, int]:
    annotations: list[dict[str, Any]] = []
    actions: Counter = Counter()
    invalid_lines = 0
    clipped_boxes = 0

    try:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        lines = label_path.read_text(encoding="latin-1").splitlines()

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            invalid_lines += 1
            continue
        try:
            source_class_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
        except ValueError:
            invalid_lines += 1
            continue
        if source_class_id < 0 or source_class_id >= len(class_names):
            invalid_lines += 1
            continue
        if not all(math.isfinite(v) for v in (xc, yc, bw, bh)) or bw <= 0 or bh <= 0:
            invalid_lines += 1
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and bw <= 1.5 and bh <= 1.5):
            invalid_lines += 1
            continue

        x1, y1 = xc - bw / 2, yc - bh / 2
        x2, y2 = xc + bw / 2, yc + bh / 2
        clipped = (x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1)
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 <= x1 or y2 <= y1:
            invalid_lines += 1
            continue
        if clipped:
            clipped_boxes += 1

        source_label = class_names[source_class_id]
        canonical, action, note = map_source_label(source_label)
        actions[action] += 1
        if canonical is None:
            continue

        nxc = (x1 + x2) / 2
        nyc = (y1 + y2) / 2
        nbw = x2 - x1
        nbh = y2 - y1
        annotations.append({
            "source_class_id": source_class_id,
            "source_label": source_label,
            "canonical_label": canonical,
            "variant_suffix": normalize_label(source_label)[1] or "",
            "x_center": nxc,
            "y_center": nyc,
            "width": nbw,
            "height": nbh,
            "line_number": line_number,
            "mapping_note": note or "",
        })

    return annotations, actions, invalid_lines, clipped_boxes


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a source-aware combined YOLO dataset from OBSEA and DEEPECOMAR."
    )
    parser.add_argument("--obsea-root", type=Path, default=Path("dataset/raw/obsea/obsea_dataset_v4.1"))
    parser.add_argument("--deepecomar-root", type=Path, default=Path("dataset/raw/deepecomar/DEEPECOMAR_DATASET_YOLO"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/processed/combined_yolo_v1"))
    parser.add_argument("--catalog", type=Path, default=Path("catalog/species.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--obsea-train-percent", type=int, default=80)
    parser.add_argument("--obsea-val-percent", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="Replace output directory if it already exists (use with care).")
    args = parser.parse_args()

    obsea_root = args.obsea_root
    deep_root = args.deepecomar_root
    output_dir = args.output_dir

    required = [
        obsea_root / "images",
        obsea_root / "labels",
        obsea_root / "obsea_dataset.json",
        deep_root / "train" / "images",
        deep_root / "train" / "labels",
        deep_root / "valid" / "images",
        deep_root / "valid" / "labels",
        deep_root / "data.yaml",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("Gerekli kaynak bulunamadı:", file=sys.stderr)
        for item in missing:
            print(" -", item, file=sys.stderr)
        return 2

    if output_dir.exists():
        if not args.force:
            print(f"Çıktı klasörü zaten var: {output_dir}", file=sys.stderr)
            print("Mevcut çıktıyı korumak için durdum. Yeni bir --output-dir kullanın veya bilinçli olarak --force verin.", file=sys.stderr)
            return 2
        shutil.rmtree(output_dir)

    if args.obsea_train_percent <= 0 or args.obsea_val_percent <= 0 or args.obsea_train_percent + args.obsea_val_percent >= 100:
        print("OBSEA train/val oranları pozitif olmalı ve toplamları 100'den küçük olmalı.", file=sys.stderr)
        return 2

    obsea_classes_obj = json.loads((obsea_root / "obsea_dataset.json").read_text(encoding="utf-8"))
    if not isinstance(obsea_classes_obj, dict):
        print("OBSEA JSON beklenen sınıf-adı -> nesne-sayısı sözlüğü biçiminde değil.", file=sys.stderr)
        return 2
    obsea_class_names = list(obsea_classes_obj.keys())
    deep_class_names = parse_deepecomar_names(deep_root / "data.yaml")

    try:
        catalog_data = json.loads(args.catalog.read_text(encoding="utf-8")) if args.catalog.exists() else {}
        catalog_names = {
            re.sub(r"\s+", " ", str(item.get("scientific_name", ""))).casefold()
            for item in catalog_data.get("species", [])
            if isinstance(item, dict)
        }
    except Exception as exc:
        print(f"Katalog okunamadı: {exc}", file=sys.stderr)
        return 2

    # Pass 1: read source image/label pairs and retain only images with at least
    # one usable fish annotation. Nothing is copied until all mapping is known.
    items: list[dict[str, Any]] = []
    source_class_stats: dict[str, Counter] = {"OBSEA": Counter(), "DEEPECOMAR": Counter()}
    excluded_source_labels: Counter = Counter()
    invalid_annotation_lines = Counter()
    clipped_box_count = Counter()
    missing_label_count = Counter()
    corrupt_images: list[str] = []
    image_extension_counts = Counter()

    source_specs: list[tuple[str, str, Path, Path, list[str]]] = [
        ("OBSEA", "all", obsea_root / "images", obsea_root / "labels", obsea_class_names),
        ("DEEPECOMAR", "train", deep_root / "train" / "images", deep_root / "train" / "labels", deep_class_names),
        ("DEEPECOMAR", "val", deep_root / "valid" / "images", deep_root / "valid" / "labels", deep_class_names),
    ]
    deep_test_images = deep_root / "test" / "images"
    deep_test_labels = deep_root / "test" / "labels"
    if deep_test_images.exists() and deep_test_labels.exists():
        source_specs.append(("DEEPECOMAR", "test", deep_test_images, deep_test_labels, deep_class_names))

    for source, source_split, images_dir, labels_dir, class_names in source_specs:
        image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        label_by_stem = {p.stem: p for p in labels_dir.glob("*.txt")}
        for image_path in image_paths:
            label_path = label_by_stem.get(image_path.stem)
            if label_path is None:
                missing_label_count[source] += 1
                continue
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                    img.verify()
            except Exception:
                corrupt_images.append(str(image_path))
                continue
            if width <= 0 or height <= 0:
                corrupt_images.append(str(image_path))
                continue

            annotations, actions, invalid_lines, clipped = read_yolo_annotations(
                label_path, class_names, width, height
            )
            source_class_stats[source].update(actions)
            for action, count in actions.items():
                if action.startswith("exclude_"):
                    excluded_source_labels[f"{source}:{action}"] += count
            invalid_annotation_lines[source] += invalid_lines
            clipped_box_count[source] += clipped
            if not annotations:
                continue

            image_hash = sha256_file(image_path)
            group_key = source_group_key(source, image_path)
            items.append({
                "source": source,
                "source_split": source_split,
                "image_path": image_path,
                "label_path": label_path,
                "width": width,
                "height": height,
                "sha256": image_hash,
                "group_key": group_key,
                "annotations": annotations,
            })
            image_extension_counts[image_path.suffix.lower()] += 1

    if not items:
        print("Kullanılabilir balık etiketi bulunan görüntü bulunamadı.", file=sys.stderr)
        return 2

    # Create a canonical source-group split. DEEPECOMAR's existing train/valid
    # designation is retained at group level; if a derived source group crosses
    # source splits, the majority split wins and the movement is reported.
    deep_group_votes: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        if item["source"] == "DEEPECOMAR":
            deep_group_votes[item["group_key"]][item["source_split"]] += 1
    deep_group_assignment: dict[str, str] = {}
    deep_group_conflicts: dict[str, dict[str, int]] = {}
    for group, votes in deep_group_votes.items():
        ordered = sorted(votes.items(), key=lambda pair: (-pair[1], pair[0]))
        chosen = ordered[0][0]
        if chosen == "all":
            chosen = "train"
        if chosen not in {"train", "val", "test"}:
            chosen = "train"
        deep_group_assignment[group] = chosen
        if len(votes) > 1:
            deep_group_conflicts[group] = dict(votes)

    # Preserve the documented OBSEA validation-camera holdout.
    # All frames from these cameras are assigned to validation.
    validation_cameras = ("aipc608uw_10_167", "c4k0193")
    obsea_group_assignment: dict[str, str] = {}

    for group in {item["group_key"] for item in items if item["source"] == "OBSEA"}:
        if any(camera in group.casefold() for camera in validation_cameras):
            split = "val"
        else:
            bucket = stable_bucket(f"OBSEA:{group}", args.seed)
            if bucket < args.obsea_train_percent:
                split = "train"
            elif bucket < args.obsea_train_percent + args.obsea_val_percent:
                split = "val"
            else:
                split = "test"

        obsea_group_assignment[group] = split

    # If exact duplicate image bytes occur across datasets or groups, link the
    # corresponding source groups so the same pixels cannot cross train/val/test.
    group_nodes = {(item["source"], item["group_key"]) for item in items}
    parent = {node: node for node in group_nodes}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            # Stable root selection makes output deterministic.
            if repr(ra) <= repr(rb):
                parent[rb] = ra
            else:
                parent[ra] = rb

    hash_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in items:
        node = (item["source"], item["group_key"])
        hash_groups[item["sha256"]].append(node)
    for nodes in hash_groups.values():
        unique_nodes = sorted(set(nodes), key=repr)
        for node in unique_nodes[1:]:
            union(unique_nodes[0], node)

    desired_split_by_group: dict[tuple[str, str], str] = {}
    for group, split in obsea_group_assignment.items():
        desired_split_by_group[("OBSEA", group)] = split
    for group, split in deep_group_assignment.items():
        desired_split_by_group[("DEEPECOMAR", group)] = split

    component_votes: dict[Any, Counter] = defaultdict(Counter)
    component_groups: dict[Any, list[tuple[str, str]]] = defaultdict(list)
    group_sizes = Counter((item["source"], item["group_key"]) for item in items)
    for node in group_nodes:
        root = find(node)
        component_groups[root].append(node)
        component_votes[root][desired_split_by_group[node]] += group_sizes[node]

    final_split_by_group: dict[tuple[str, str], str] = {}
    duplicate_linked_components = 0
    duplicate_split_overrides = 0
    for root, nodes in component_groups.items():
        votes = component_votes[root]
        chosen = sorted(votes.items(), key=lambda pair: (-pair[1], split_priority(pair[0])))[0][0]
        if len(nodes) > 1:
            duplicate_linked_components += 1
        for node in nodes:
            if desired_split_by_group[node] != chosen:
                duplicate_split_overrides += 1
            final_split_by_group[node] = chosen

    # Stable canonical class IDs, independent of source-specific ID numbering.
    canonical_labels = sorted({ann["canonical_label"] for item in items for ann in item["annotations"]})
    if "unidentified_fish" in canonical_labels:
        canonical_labels = [name for name in canonical_labels if name != "unidentified_fish"] + ["unidentified_fish"]
    output_class_ids = {name: idx for idx, name in enumerate(canonical_labels)}

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    image_counts = Counter()
    object_counts = Counter()
    object_counts_by_split: dict[str, Counter] = defaultdict(Counter)
    source_split_image_counts = Counter()
    group_split_counts = Counter()
    seen_output_names: set[str] = set()
    sha_to_sources: dict[str, set[str]] = defaultdict(set)
    class_image_counts: dict[str, Counter] = defaultdict(Counter)
    source_class_mapping_rows: dict[tuple[str, int, str], dict[str, Any]] = {}

    for item in items:
        source = item["source"]
        group = item["group_key"]
        item["output_split"] = final_split_by_group[(source, group)]

    # Record every source class mapping (including excluded and generic labels).
    for source, _, _, _, class_names in source_specs:
        for class_id, source_label in enumerate(class_names):
            canonical, action, note = map_source_label(source_label)
            source_class_mapping_rows[(source, class_id, source_label)] = {
                "source": source,
                "source_class_id": class_id,
                "source_class_label": source_label,
                "canonical_label": canonical or "",
                "output_class_id": output_class_ids.get(canonical, "") if canonical else "",
                "action": action,
                "note": note or "",
            }

    for item in items:
        source = item["source"]
        split = item["output_split"]
        image_path: Path = item["image_path"]
        group = item["group_key"]
        source_prefix = "obsea" if source == "OBSEA" else "deepecomar"
        output_name = f"{source_prefix}__{image_path.stem}{image_path.suffix.lower()}"
        if output_name in seen_output_names:
            output_name = f"{source_prefix}__{image_path.stem}__{item['sha256'][:8]}{image_path.suffix.lower()}"
        seen_output_names.add(output_name)

        destination_image = output_dir / "images" / split / output_name
        destination_label = output_dir / "labels" / split / f"{Path(output_name).stem}.txt"
        shutil.copy2(image_path, destination_image)

        label_lines: list[str] = []
        per_image_classes = Counter()
        for ann in item["annotations"]:
            canonical = ann["canonical_label"]
            output_id = output_class_ids[canonical]
            label_lines.append(
                f"{output_id} {ann['x_center']:.8f} {ann['y_center']:.8f} "
                f"{ann['width']:.8f} {ann['height']:.8f}"
            )
            per_image_classes[canonical] += 1
            object_counts[canonical] += 1
            object_counts_by_split[split][canonical] += 1
            class_image_counts[canonical][split] += 1
            annotation_rows.append({
                "output_split": split,
                "output_image": output_name,
                "source": source,
                "source_image": str(image_path),
                "source_group": group,
                "source_class_id": ann["source_class_id"],
                "source_class_label": ann["source_label"],
                "variant_suffix": ann["variant_suffix"],
                "output_class_id": output_id,
                "output_class_label": canonical,
                "x_center": f"{ann['x_center']:.8f}",
                "y_center": f"{ann['y_center']:.8f}",
                "width": f"{ann['width']:.8f}",
                "height": f"{ann['height']:.8f}",
                "source_label_line": ann["line_number"],
                "mapping_note": ann["mapping_note"],
            })
        destination_label.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        manifest_rows.append({
            "source": source,
            "source_split": item["source_split"],
            "output_split": split,
            "source_image": str(image_path),
            "output_image": f"images/{split}/{output_name}",
            "source_group": group,
            "sha256": item["sha256"],
            "width": item["width"],
            "height": item["height"],
            "object_count": len(item["annotations"]),
            "class_counts_json": json.dumps(dict(per_image_classes), ensure_ascii=False, sort_keys=True),
        })
        image_counts[split] += 1
        source_split_image_counts[(source, split)] += 1
        group_split_counts[(source, split, group)] += 1
        sha_to_sources[item["sha256"]].add(source)

    # data.yaml: JSON list syntax is valid YAML and safely quotes class names.
    data_yaml = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(canonical_labels)}\n"
        f"names: {json.dumps(canonical_labels, ensure_ascii=False)}\n"
    )
    (output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    write_csv(
        output_dir / "manifest.csv",
        ["source", "source_split", "output_split", "source_image", "output_image", "source_group", "sha256", "width", "height", "object_count", "class_counts_json"],
        manifest_rows,
    )
    write_csv(
        output_dir / "annotations.csv",
        ["output_split", "output_image", "source", "source_image", "source_group", "source_class_id", "source_class_label", "variant_suffix", "output_class_id", "output_class_label", "x_center", "y_center", "width", "height", "source_label_line", "mapping_note"],
        annotation_rows,
    )
    write_csv(
        output_dir / "class_mapping.csv",
        ["source", "source_class_id", "source_class_label", "canonical_label", "output_class_id", "action", "note"],
        list(source_class_mapping_rows.values()),
    )

    class_report = []
    for class_name in canonical_labels:
        class_report.append({
            "class_id": output_class_ids[class_name],
            "class_name": class_name,
            "catalog_match": class_name.casefold() in catalog_names,
            "total_objects": object_counts[class_name],
            "train_objects": object_counts_by_split["train"][class_name],
            "val_objects": object_counts_by_split["val"][class_name],
            "test_objects": object_counts_by_split["test"][class_name],
        })

    duplicate_hash_count = sum(1 for sources in sha_to_sources.values() if len(sources) > 1)
    report = {
        "dataset_name": "BalikPusula combined OBSEA + DEEPECOMAR candidate pool",
        "version": "v1",
        "seed": args.seed,
        "split_policy": {
            "OBSEA": f"AIPC608UW_10_167 and C4k0193 camera groups reserved for val; remaining date-camera groups hashed into {args.obsea_train_percent}% train, {args.obsea_val_percent}% val, remainder test",
            "DEEPECOMAR": "existing train/valid designation retained at source-group level; if a derived source group crosses splits, majority split is used",
            "grouping_note": "All images sharing a source group are assigned to one output split.",
        },
        "source_inputs": {
            "OBSEA": str(obsea_root),
            "DEEPECOMAR": str(deep_root),
            "catalog": str(args.catalog),
        },
        "counts": {
            "output_images": len(manifest_rows),
            "output_annotations": len(annotation_rows),
            "output_classes": len(canonical_labels),
            "images_by_split": dict(image_counts),
            "images_by_source_and_split": {f"{src}:{split}": count for (src, split), count in source_split_image_counts.items()},
            "invalid_annotation_lines": dict(invalid_annotation_lines),
            "clipped_boxes": dict(clipped_box_count),
            "images_missing_label": dict(missing_label_count),
            "corrupt_images": corrupt_images,
            "exact_duplicate_hashes_across_sources": duplicate_hash_count,
            "deep_groups_crossing_original_splits": deep_group_conflicts,
            "duplicate_linked_group_components": duplicate_linked_components,
            "duplicate_split_group_overrides": duplicate_split_overrides,
        },
        "label_mapping_actions": dict(source_class_stats["OBSEA"] + source_class_stats["DEEPECOMAR"]),
        "class_report": class_report,
        "important_limitations": [
            "This is a candidate detection pool, not yet approved for model training.",
            "OBSEA and DEEPECOMAR come from different geographic/source domains; evaluate cross-domain generalization.",
            "Rare classes remain in the pool and must be reviewed before training or class balancing.",
            "Non-fish annotations are omitted because the target is fish detection; images are retained only when at least one fish annotation remains.",
            "Generic labels are mapped to unidentified_fish and are not treated as species-level labels.",
            "iNaturalist classification photos are not included in this YOLO pool; they will be handled separately.",
        ],
    }
    (output_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    sources_md = """# Combined dataset source notes\n\nThis processed candidate pool was generated from:\n\n- OBSEA dataset v4.1 (Zenodo record 14888328; cite the dataset and retain its CC BY 4.0 attribution).\n- DEEPECOMAR YOLO dataset (Roboflow Universe source URL and CC BY 4.0 attribution are recorded in its source `data.yaml`).\n\nOriginal archives and source images were not modified. See `manifest.csv`, `annotations.csv`, and `class_mapping.csv` for traceability. Review the upstream dataset citation and license terms before redistribution.\n"""
    (output_dir / "SOURCES.md").write_text(sources_md, encoding="utf-8")

    print("\nBİRLEŞTİRİLMİŞ ADAY YOLO HAVUZU OLUŞTURULDU")
    print("Çıktı:", output_dir)
    print("Sınıf sayısı:", len(canonical_labels))
    print("Görüntü sayısı:", len(manifest_rows))
    print("Nesne kutusu:", len(annotation_rows))
    print("Bölümlere göre görüntü:", dict(image_counts))
    print("Geçersiz etiket satırı:", dict(invalid_annotation_lines))
    print("Sınırdan kırpılan kutu:", dict(clipped_box_count))
    print("Eksik etiket dosyası:", dict(missing_label_count))
    print("Bozuk görüntü:", len(corrupt_images))
    print("DEEPECOMAR kaynak grubu split çakışması:", len(deep_group_conflicts))
    print("Çıktı dosyaları: data.yaml, manifest.csv, annotations.csv, class_mapping.csv, build_report.json, SOURCES.md")
    print("\nÖNEMLİ: Bu havuz henüz eğitim için onaylanmış değildir. Önce build_report.json ve class_mapping.csv incelenmelidir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build grouped and image-deduplicated five-class YOLO dataset v1.2."""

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

CLASS_NAMES = [
    "Chromis chromis",
    "Coris julis",
    "Diplodus sargus",
    "Diplodus vulgaris",
    "other_fish",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
TARGET_SPECIES = set(CLASS_NAMES[:-1])
SPLITS = ("train", "val", "test")

VIVO_VAL_DATES = {
    "20180909", "20180912", "20180913", "20180919",
    "20181019", "20181123", "20181204", "20190217",
    "20190219", "20190220", "20190221", "20190330",
    "20190331", "20190601",
}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV başlığı bulunamadı: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mapped_class(label):
    label = label.strip()
    if not label:
        raise ValueError("Boş sınıf etiketi bulundu.")
    return label if label in TARGET_SPECIES else "other_fish"


def parse_box(row, row_number):
    names = ("x_center", "y_center", "width", "height")
    try:
        values = tuple(float(row[n]) for n in names)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"annotations.csv satır {row_number}: {exc}") from exc

    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"Satır {row_number}: NaN/sonsuz bbox")
    x, y, w, h = values
    if w <= 0 or h <= 0:
        raise ValueError(f"Satır {row_number}: pozitif olmayan bbox")
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError(f"Satır {row_number}: normalize aralık dışında bbox")
    if x - w / 2 < -1e-6 or y - h / 2 < -1e-6:
        raise ValueError(f"Satır {row_number}: bbox sol/üst sınır dışında")
    if x + w / 2 > 1 + 1e-6 or y + h / 2 > 1 + 1e-6:
        raise ValueError(f"Satır {row_number}: bbox sağ/alt sınır dışında")
    return values


def assign_split(row):
    source = row["source"].strip().upper()
    source_image = row["source_image"]
    filename = Path(source_image).name
    group = row["source_group"]

    if source == "OBSEA":
        split = row["output_split"]
        if split not in SPLITS:
            raise ValueError(f"Geçersiz OBSEA split: {split}")
        return split, f"OBSEA|{group}"

    if source != "DEEPECOMAR":
        raise ValueError(f"Beklenmeyen kaynak: {source}")

    lower = filename.lower()

    if lower.startswith("vlcsnap"):
        return "train", "DEEPECOMAR|VLCsnap|all"

    if lower.startswith("vivo_"):
        match = re.search(r"vivo_(\d{8})_", lower)
        if not match:
            raise ValueError(f"VIVO tarihi okunamadı: {filename}")
        date = match.group(1)
        split = "val" if date in VIVO_VAL_DATES else "train"
        return split, f"DEEPECOMAR|VIVO|{date}"

    if group in {"E01L_-1", "E01L_-2"}:
        return "train", f"DEEPECOMAR|{group}"

    if group == "E01L_-3":
        return "val", f"DEEPECOMAR|{group}"

    raise ValueError(
        f"Gruplandırma kuralı bulunamadı: source_image={source_image}, "
        f"source_group={group}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path("dataset/processed/combined_yolo_v1"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("dataset/processed/yolo_five_class_v1_2_grouped"),
    )
    args = parser.parse_args()

    input_root = args.input_dir.resolve()
    output_root = args.output_dir.resolve()

    if not input_root.is_dir():
        print(f"Girdi klasörü bulunamadı: {input_root}", file=sys.stderr)
        return 2

    if (
        output_root == input_root
        or input_root in output_root.parents
        or output_root in input_root.parents
    ):
        print("HATA: Çıktı klasörü girdi havuzuyla çakışamaz.", file=sys.stderr)
        return 2

    if output_root.exists():
        print(
            f"HATA: Çıktı zaten mevcut: {output_root}\n"
            "Mevcut dosyaları korumak için işlem durduruldu.",
            file=sys.stderr,
        )
        return 2

    manifest_fields, manifest_rows = read_csv(input_root / "manifest.csv")
    annotation_fields, annotation_rows = read_csv(input_root / "annotations.csv")

    required_m = {
        "source", "output_split", "source_image", "output_image",
        "source_group", "sha256",
    }
    required_a = {
        "output_split", "output_image", "output_class_label",
        "x_center", "y_center", "width", "height",
    }

    if not required_m.issubset(manifest_fields):
        raise ValueError(f"Manifest eksik kolonlar: {required_m - set(manifest_fields)}")
    if not required_a.issubset(annotation_fields):
        raise ValueError(f"Annotations eksik kolonlar: {required_a - set(annotation_fields)}")

    # Eski split + dosya adı, kaynak havuzundaki görüntü anahtarıdır.
    manifest_by_key = {}
    new_split_by_key = {}
    split_group_by_key = {}

    for row in manifest_rows:
        old_split = row["output_split"]
        filename = Path(row["output_image"]).name
        key = (old_split, filename)

        if key in manifest_by_key:
            raise ValueError(f"Manifest içinde yinelenen anahtar: {key}")

        new_split, split_group = assign_split(row)
        manifest_by_key[key] = row
        new_split_by_key[key] = new_split
        split_group_by_key[key] = split_group

    annotations_by_key = defaultdict(list)
    duplicate_boxes_removed = 0
    seen_boxes = defaultdict(set)

    for row_number, row in enumerate(annotation_rows, start=2):
        key = (row["output_split"], Path(row["output_image"]).name)
        if key not in manifest_by_key:
            raise ValueError(f"Manifestte bulunmayan anotasyon: {key}")

        class_name = mapped_class(row["output_class_label"])
        box = parse_box(row, row_number)
        class_id = CLASS_TO_ID[class_name]
        signature = (class_id, *box)

        if signature in seen_boxes[key]:
            duplicate_boxes_removed += 1
            continue

        seen_boxes[key].add(signature)
        annotations_by_key[key].append({
            "class_id": class_id,
            "class_name": class_name,
            "box": box,
            "source_row": dict(row),
        })

    empty = [key for key in manifest_by_key if not annotations_by_key[key]]
    if empty:
        raise ValueError(f"Anotasyonsuz görüntüler var. İlk örnekler: {empty[:5]}")

    # Kaynak dosyalarını doğrula; hiçbir çıktı bu kontrolden önce oluşturulmaz.
    for key, row in manifest_by_key.items():
        source_path = (input_root / row["output_image"]).resolve()
        if input_root not in source_path.parents or not source_path.is_file():
            raise ValueError(f"Görüntü bulunamadı/güvenli değil: {source_path}")

        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if row["sha256"] and digest.lower() != row["sha256"].lower():
            raise ValueError(f"SHA256 uyuşmazlığı: {source_path}")

    # Aynı SHA256'ya sahip görüntüleri tekilleştir.
    # Aynı görsel farklı split veya farklı etiketlerle gelirse dur.
    by_hash = defaultdict(list)
    for key, row in manifest_by_key.items():
        by_hash[row["sha256"].lower()].append(key)

    kept_keys = []
    duplicate_images_removed = 0

    for digest, keys in sorted(by_hash.items()):
        keys = sorted(
            keys,
            key=lambda k: (
                manifest_by_key[k]["source"],
                manifest_by_key[k]["source_image"],
                manifest_by_key[k]["output_image"],
            ),
        )
        reference = keys[0]
        reference_split = new_split_by_key[reference]
        reference_boxes = sorted(
            (a["class_id"], *a["box"]) for a in annotations_by_key[reference]
        )

        for other in keys[1:]:
            other_boxes = sorted(
                (a["class_id"], *a["box"]) for a in annotations_by_key[other]
            )
            if new_split_by_key[other] != reference_split:
                raise ValueError(
                    f"Aynı SHA256 farklı split'lere düşüyor: {digest}, "
                    f"{reference_split} / {new_split_by_key[other]}"
                )
            if other_boxes != reference_boxes:
                raise ValueError(
                    f"Aynı SHA256 için anotasyonlar farklı: {digest}"
                )
            duplicate_images_removed += 1

        kept_keys.append(reference)

    # Çıktıyı ancak tüm kontroller geçtikten sonra oluştur.
    for split in SPLITS:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    new_manifest = []
    new_annotations = []
    class_box_counts = Counter()
    split_image_counts = Counter()
    split_box_counts = Counter()
    split_group_splits = {}

    for key in sorted(kept_keys, key=lambda k: (new_split_by_key[k], k[1])):
        old_split, filename = key
        row = manifest_by_key[key]
        split = new_split_by_key[key]
        split_group = split_group_by_key[key]

        if split_group in split_group_splits and split_group_splits[split_group] != split:
            raise ValueError(f"Grup split'ler arasında bölündü: {split_group}")
        split_group_splits[split_group] = split

        source_path = input_root / row["output_image"]
        destination = output_root / "images" / split / filename
        shutil.copy2(source_path, destination)

        label_path = output_root / "labels" / split / f"{Path(filename).stem}.txt"
        with label_path.open("w", encoding="utf-8") as f:
            for annotation in annotations_by_key[key]:
                x, y, w, h = annotation["box"]
                f.write(
                    f"{annotation['class_id']} "
                    f"{x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
                )
                class_box_counts[annotation["class_name"]] += 1
                split_box_counts[(split, annotation["class_name"])] += 1

                out_annotation = dict(annotation["source_row"])
                out_annotation["output_split"] = split
                out_annotation["output_image"] = f"images/{split}/{filename}"
                out_annotation["model_class_id"] = annotation["class_id"]
                out_annotation["model_class_label"] = annotation["class_name"]
                new_annotations.append(out_annotation)

        out_row = dict(row)
        out_row["original_output_split"] = old_split
        out_row["output_split"] = split
        out_row["split_group"] = split_group
        out_row["input_output_image"] = row["output_image"]
        out_row["output_image"] = f"images/{split}/{filename}"
        out_row["model_class_count_json"] = json.dumps(
            dict(Counter(a["class_id"] for a in annotations_by_key[key])),
            ensure_ascii=False,
        )
        new_manifest.append(out_row)
        split_image_counts[split] += 1

    # Son kontroller: kopya SHA ve split grup ayrımı.
    output_hashes = [manifest_by_key[k]["sha256"].lower() for k in kept_keys]
    if len(output_hashes) != len(set(output_hashes)):
        raise ValueError("Çıktıda yinelenen SHA256 kaldı.")

    manifest_out_fields = list(manifest_fields)
    for field in (
        "original_output_split", "split_group",
        "input_output_image", "model_class_count_json",
    ):
        if field not in manifest_out_fields:
            manifest_out_fields.append(field)

    annotation_out_fields = list(annotation_fields)
    for field in ("model_class_id", "model_class_label"):
        if field not in annotation_out_fields:
            annotation_out_fields.append(field)

    write_csv(output_root / "manifest.csv", manifest_out_fields, new_manifest)
    write_csv(output_root / "annotations.csv", annotation_out_fields, new_annotations)

    source_classes = sorted({r["output_class_label"] for r in annotation_rows})
    mapping_rows = []
    for source_class in source_classes:
        mapped = mapped_class(source_class)
        mapping_rows.append({
            "candidate_pool_class": source_class,
            "model_class_id": CLASS_TO_ID[mapped],
            "model_class_label": mapped,
            "mapping_rule": (
                "keep_target_species"
                if source_class in TARGET_SPECIES
                else "map_to_other_fish"
            ),
        })

    write_csv(
        output_root / "class_mapping.csv",
        ["candidate_pool_class", "model_class_id", "model_class_label", "mapping_rule"],
        mapping_rows,
    )

    yaml_lines = [
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    yaml_lines.extend(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    (output_root / "data.yaml").write_text(
        "\n".join(yaml_lines) + "\n", encoding="utf-8"
    )

    report = {
        "dataset_name": "BalikPusula five-class YOLO dataset",
        "version": "v1.2-grouped-deduplicated",
        "input_candidate_pool": str(args.input_dir),
        "classes": CLASS_NAMES,
        "images_total": len(new_manifest),
        "images_by_split": dict(split_image_counts),
        "boxes_total": len(new_annotations),
        "boxes_by_class": dict(class_box_counts),
        "boxes_by_split_and_class": {
            f"{split}:{name}": split_box_counts[(split, name)]
            for split in SPLITS for name in CLASS_NAMES
        },
        "duplicate_images_removed": duplicate_images_removed,
        "duplicate_boxes_removed": duplicate_boxes_removed,
        "split_group_count": len(split_group_splits),
        "vivo_validation_dates": sorted(VIVO_VAL_DATES),
        "vlcsnap_policy": "All VLCsnap images assigned to train.",
        "e01l_policy": "E01L_-1 and E01L_-2 train; E01L_-3 val.",
        "obsea_policy": "Original OBSEA split preserved.",
        "test_set_limitation": (
            "The independent test set remains the original OBSEA test split."
        ),
        "source_pool_preserved": True,
    }
    (output_root / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    limitations = """# BalikPusula YOLO v1.2

This dataset is derived from `combined_yolo_v1`. The source candidate pool is not modified.

The split policy groups VIVO images by capture date, assigns all VLCsnap images to
training, assigns E01L_-1 and E01L_-2 to training and E01L_-3 to validation, and
preserves the original OBSEA splits.

Exact duplicate images are removed using SHA256. Duplicate images with conflicting
splits or annotations cause the build to stop.

The independent test split remains OBSEA-only. It must not be used for iterative
training or model selection.
"""
    (output_root / "SPLIT_LIMITATIONS.md").write_text(
        limitations, encoding="utf-8"
    )

    print("\nV1.2 VERİ SETİ OLUŞTURULDU")
    print("Çıktı:", output_root)
    print("Görüntü:", len(new_manifest))
    print("Split dağılımı:", dict(split_image_counts))
    print("Kutu:", len(new_annotations))
    print("Sınıf kutuları:", dict(class_box_counts))
    print("Kaldırılan birebir kopya görüntü:", duplicate_images_removed)
    print("Kaldırılan yinelenen kutu:", duplicate_boxes_removed)
    print("Grup sayısı:", len(split_group_splits))
    print("Test kümesi: orijinal OBSEA test ayrımı")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

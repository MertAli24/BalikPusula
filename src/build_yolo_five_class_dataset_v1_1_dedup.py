#!/usr/bin/env python3
"""Build a five-class YOLO dataset from BalikPusula's combined candidate pool.

The input candidate pool is never modified. All fish annotations outside the
four target species are mapped to the catch-all class ``other_fish``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CLASS_NAMES = [
    "Chromis chromis",
    "Coris julis",
    "Diplodus sargus",
    "Diplodus vulgaris",
    "other_fish",
]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
TARGET_SPECIES = set(CLASS_NAMES[:-1])
SPLITS = ("train", "val", "test")


def image_key(split: str, image_value: str) -> tuple[str, str]:
    return split, Path(image_value).name


def model_class(source_class: str) -> str:
    """Keep the four target species; map every other fish label to other_fish."""
    return source_class if source_class in TARGET_SPECIES else "other_fish"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Gerekli dosya bulunamadı: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV başlık satırı bulunamadı: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_box(row: dict[str, str], row_number: int) -> tuple[float, float, float, float]:
    names = ("x_center", "y_center", "width", "height")
    try:
        values = tuple(float(row[name]) for name in names)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"annotations.csv satır {row_number}: bbox sayısal değil: {exc}") from exc

    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"annotations.csv satır {row_number}: bbox NaN/sonsuz değer içeriyor")

    x, y, width, height = values
    if width <= 0 or height <= 0:
        raise ValueError(f"annotations.csv satır {row_number}: bbox genişlik/yükseklik pozitif değil")
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
        raise ValueError(f"annotations.csv satır {row_number}: bbox normalize aralık dışında: {values}")
    if x - width / 2 < -1e-6 or y - height / 2 < -1e-6 or x + width / 2 > 1 + 1e-6 or y + height / 2 > 1 + 1e-6:
        raise ValueError(f"annotations.csv satır {row_number}: bbox görüntü sınırlarının dışında: {values}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dört hedef tür + other_fish sınıfıyla ayrı bir YOLO veri seti oluştur."
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path("dataset/processed/combined_yolo_v1"),
        help="Birleştirilmiş aday havuz klasörü",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("dataset/processed/yolo_five_class_v1"),
        help="Yeni beş sınıflı veri setinin klasörü",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Çıktı klasörü varsa silip yeniden oluştur (dikkatli kullan).",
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
        print("HATA: Çıktı klasörü girdi havuzuyla aynı olamaz veya onu kapsayamaz.", file=sys.stderr)
        return 2
    if output_root.exists() and not args.force:
        print(
            f"Çıktı klasörü zaten var: {output_root}\n"
            "Mevcut dosyaları korumak için durdum. Yeni bir --output-dir seç veya "
            "eski çıktıyı gerçekten değiştirmek istiyorsan --force kullan.",
            file=sys.stderr,
        )
        return 2

    try:
        manifest_fields, manifest_rows = read_csv(input_root / "manifest.csv")
        annotation_fields, annotation_rows = read_csv(input_root / "annotations.csv")
    except (FileNotFoundError, ValueError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 2

    required_manifest = {"source", "source_split", "output_split", "source_image", "output_image", "source_group", "sha256", "width", "height"}
    required_annotations = {"output_split", "output_image", "source", "source_image", "source_group", "output_class_label", "x_center", "y_center", "width", "height"}
    if not required_manifest.issubset(manifest_fields):
        print(f"HATA: manifest.csv eksik kolonlar: {sorted(required_manifest - set(manifest_fields))}", file=sys.stderr)
        return 2
    if not required_annotations.issubset(annotation_fields):
        print(f"HATA: annotations.csv eksik kolonlar: {sorted(required_annotations - set(annotation_fields))}", file=sys.stderr)
        return 2

    manifest_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for row_number, row in enumerate(manifest_rows, start=2):
        split = row["output_split"]
        if split not in SPLITS:
            print(f"HATA: manifest.csv satır {row_number}: tanınmayan split {split!r}", file=sys.stderr)
            return 2
        key = image_key(split, row["output_image"])
        if key in manifest_by_key:
            print(f"HATA: manifest içinde yinelenen görüntü anahtarı: {key}", file=sys.stderr)
            return 2
        manifest_by_key[key] = row

    annotations_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    remapped_annotation_rows: list[dict[str, Any]] = []
    # Deduplicate exact boxes after mapping to model classes. This also catches
    # duplicate source labels that collapse into the same catch-all class.
    seen_boxes_by_image: dict[tuple[str, str], set[tuple[Any, ...]]] = defaultdict(set)
    duplicate_annotations_removed = Counter()
    box_counts = Counter()
    class_images: dict[str, set[tuple[str, str]]] = {name: set() for name in CLASS_NAMES}
    split_box_counts: dict[str, Counter] = {split: Counter() for split in SPLITS}
    source_split_box_counts: dict[str, Counter] = {source: Counter() for source in ("OBSEA", "DEEPECOMAR")}

    for row_number, row in enumerate(annotation_rows, start=2):
        split = row["output_split"]
        key = image_key(split, row["output_image"])
        if key not in manifest_by_key:
            print(f"HATA: annotations.csv satır {row_number}, manifest.csv içinde yok: {key}", file=sys.stderr)
            return 2
        source_class = row["output_class_label"].strip()
        if not source_class:
            print(f"HATA: annotations.csv satır {row_number}: boş sınıf etiketi", file=sys.stderr)
            return 2
        mapped_class = model_class(source_class)
        try:
            box = parse_box(row, row_number)
        except ValueError as exc:
            print(f"HATA: {exc}", file=sys.stderr)
            return 2

        class_id = CLASS_TO_ID[mapped_class]
        box_signature = (class_id, *box)
        if box_signature in seen_boxes_by_image[key]:
            duplicate_annotations_removed[split] += 1
            continue
        seen_boxes_by_image[key].add(box_signature)

        annotations_by_key[key].append({"class_id": class_id, "box": box})
        class_images[mapped_class].add(key)
        box_counts[mapped_class] += 1
        split_box_counts[split][mapped_class] += 1
        source_split_box_counts[manifest_by_key[key]["source"]][mapped_class] += 1

        enriched = dict(row)
        enriched["model_class_id"] = class_id
        enriched["model_class_label"] = mapped_class
        remapped_annotation_rows.append(enriched)

    # The source candidate pool should contain only images with at least one
    # remaining fish annotation. Fail rather than silently create empty labels.
    empty_images = [key for key in manifest_by_key if not annotations_by_key.get(key)]
    if empty_images:
        print(
            f"HATA: {len(empty_images)} manifest görüntüsünün balık anotasyonu yok. "
            f"İlk örnekler: {empty_images[:5]}",
            file=sys.stderr,
        )
        return 2

    missing_images = []
    for key, row in manifest_by_key.items():
        relative = Path(row["output_image"])
        source_path = (input_root / relative).resolve()
        if input_root not in source_path.parents or not source_path.is_file():
            missing_images.append((key, str(source_path)))
    if missing_images:
        print(f"HATA: {len(missing_images)} görüntü dosyası bulunamadı/güvenli değil. İlk örnek: {missing_images[:3]}", file=sys.stderr)
        return 2

    # All input and annotation checks are complete. Only now touch the output.
    if output_root.exists():
        shutil.rmtree(output_root)
    for split in SPLITS:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    new_manifest_rows = []
    copied = 0
    for key, row in manifest_by_key.items():
        split, filename = key
        source_path = input_root / row["output_image"]
        destination_image = output_root / "images" / split / filename
        shutil.copy2(source_path, destination_image)
        copied += 1

        label_path = output_root / "labels" / split / f"{Path(filename).stem}.txt"
        with label_path.open("w", encoding="utf-8") as handle:
            for annotation in annotations_by_key[key]:
                x, y, width, height = annotation["box"]
                handle.write(
                    f"{annotation['class_id']} {x:.8f} {y:.8f} {width:.8f} {height:.8f}\n"
                )

        new_row = dict(row)
        new_row["input_output_image"] = row["output_image"]
        new_row["output_image"] = f"images/{split}/{filename}"
        new_row["model_class_count_json"] = json.dumps(
            dict(Counter(a["class_id"] for a in annotations_by_key[key])),
            ensure_ascii=False,
        )
        new_manifest_rows.append(new_row)

    yaml_lines = [
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    (output_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest_out_fields = list(manifest_fields)
    if "input_output_image" not in manifest_out_fields:
        manifest_out_fields.append("input_output_image")
    manifest_out_fields.append("model_class_count_json")
    write_csv(output_root / "manifest.csv", manifest_out_fields, new_manifest_rows)

    annotation_out_fields = list(annotation_fields) + ["model_class_id", "model_class_label"]
    write_csv(output_root / "annotations.csv", annotation_out_fields, remapped_annotation_rows)

    mapping_rows = []
    source_classes = sorted({row["output_class_label"] for row in annotation_rows})
    for source_class in source_classes:
        mapped = model_class(source_class)
        mapping_rows.append({
            "candidate_pool_class": source_class,
            "model_class_id": CLASS_TO_ID[mapped],
            "model_class_label": mapped,
            "mapping_rule": "keep_target_species" if source_class in TARGET_SPECIES else "map_to_other_fish",
        })
    write_csv(
        output_root / "class_mapping.csv",
        ["candidate_pool_class", "model_class_id", "model_class_label", "mapping_rule"],
        mapping_rows,
    )

    image_counts_by_split = Counter(key[0] for key in manifest_by_key)
    image_counts_by_source_split = Counter(
        (row["source"], row["output_split"]) for row in manifest_by_key.values()
    )
    class_images_report = {
        name: {
            "total_images": len(class_images[name]),
            "images_by_split": {
                split: sum(1 for key in class_images[name] if key[0] == split)
                for split in SPLITS
            },
            "images_by_source": {
                source: sum(
                    1 for key in class_images[name]
                    if manifest_by_key[key]["source"] == source
                )
                for source in ("OBSEA", "DEEPECOMAR")
            },
            "boxes": box_counts[name],
            "boxes_by_split": {split: split_box_counts[split][name] for split in SPLITS},
            "boxes_by_source": {
                source: source_split_box_counts[source][name]
                for source in ("OBSEA", "DEEPECOMAR")
            },
        }
        for name in CLASS_NAMES
    }

    report = {
        "dataset_name": "BalikPusula five-class YOLO dataset",
        "version": "v1.1-deduplicated",
        "input_candidate_pool": str(args.input_dir),
        "class_names": CLASS_NAMES,
        "images_total": len(manifest_by_key),
        "images_by_split": dict(image_counts_by_split),
        "images_by_source_and_split": {
            f"{source}:{split}": image_counts_by_source_split[(source, split)]
            for source in ("OBSEA", "DEEPECOMAR") for split in SPLITS
        },
        "input_annotations_total": len(annotation_rows),
        "annotations_total": len(remapped_annotation_rows),
        "duplicate_annotations_removed": dict(duplicate_annotations_removed),
        "duplicate_annotations_removed_total": sum(duplicate_annotations_removed.values()),
        "boxes_by_class": dict(box_counts),
        "class_details": class_images_report,
        "test_set_limitation": "Current test split contains OBSEA only; DEEPECOMAR has no independent test split in the source candidate pool.",
        "other_fish_definition": "All fish classes other than the four selected target species, including unidentified_fish, are mapped to other_fish. It is not a species-level identification.",
        "source_pool_preserved": True,
    }
    (output_root / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    limitations = """# Five-class YOLO dataset v1\n\nThis dataset is derived from `combined_yolo_v1`; the source candidate pool is not modified.\n\nClasses:\n- `Chromis chromis`\n- `Coris julis`\n- `Diplodus sargus`\n- `Diplodus vulgaris`\n- `other_fish` — all other annotated fish classes, including unidentified fish. This is a catch-all detector label, not a species identification.\n\nThe current test split contains OBSEA images only. DEEPECOMAR contributes to train and validation, but does not have an independent test split in this dataset. Results must be reported with that limitation.\n\nSee `build_report.json`, `manifest.csv`, `annotations.csv`, and `class_mapping.csv` for counts and traceability.\n"""
    (output_root / "SPLIT_LIMITATIONS.md").write_text(limitations, encoding="utf-8")

    print("BEŞ SINIFLI YOLO VERİ SETİ OLUŞTURULDU")
    print(f"Çıktı: {output_root}")
    print(f"Sınıf sayısı: {len(CLASS_NAMES)}")
    print(f"Görüntü sayısı: {copied}")
    print(f"Nesne kutusu: {len(remapped_annotation_rows)}")
    print("Tekrarlı kutu kaldırıldı:", dict(duplicate_annotations_removed))
    print("Toplam kaldırılan tekrarlı kutu:", sum(duplicate_annotations_removed.values()))
    print("Bölümlere göre görüntü:", dict(image_counts_by_split))
    print("Sınıflara göre kutu:", dict(box_counts))
    print("Oluşturulan dosyalar: data.yaml, manifest.csv, annotations.csv, class_mapping.csv, build_report.json, SPLIT_LIMITATIONS.md")
    print("UYARI: Test kümesi yalnızca OBSEA içeriyor; DEEPECOMAR bağımsız test kümesi değildir.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path("dataset/raw/deepecomar/DEEPECOMAR_DATASET_YOLO")
OUTPUT = Path("outputs/deepecomar_crop_candidate_audit.csv")

CLASS_NAMES = [
    "Afish poly",
    "Chromis chromis",
    "Coris julis",
    "Dentex dentex",
    "Diplodus annularis",
    "Diplodus puntazzo",
    "Diplodus sargus",
    "Diplodus sp-",
    "Diplodus vulgaris",
    "Epinephelus marginatus",
    "Lithognathus mormyrus",
    "Mugilidae prob Chelon",
    "Mullus sp-",
    "Oblada melanura",
    "Pomatous salator",
    "Sarpa salpa",
    "Seriola dumerilii",
    "Serranus cabrilla",
    "Serranus scriba",
    "Sparus aurata",
    "Sphyraena sp-",
    "Symphodus sp-",
    "labrid unid-",
    "small",
    "taca",
]

THRESHOLDS = (32, 48, 64, 80, 100)
QUALITY_MIN_SIDE = 80
QUALITY_MIN_AREA = 12_000
QUALITY_MAX_ASPECT_RATIO = 3.0
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def source_frame_key(path: Path) -> str:
    """Remove the Roboflow augmentation suffix from a source-frame filename."""
    return re.sub(r"\.rf\.[^.]+$", "", path.stem)


def find_image(image_dir: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    matches = sorted(image_dir.glob(stem + ".*"))
    return matches[0] if matches else None


def empty_stats() -> dict:
    return {
        "boxes": {threshold: 0 for threshold in THRESHOLDS},
        "images": {threshold: set() for threshold in THRESHOLDS},
        "quality_boxes": 0,
        "quality_images": set(),
    }


def analyze_split(split: str) -> dict[int, dict]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Eksik klasör: {image_dir} veya {label_dir}")

    stats = defaultdict(empty_stats)
    seen_frames: set[str] = set()
    seen_hashes: set[str] = set()
    missing_images = 0
    invalid_rows = 0
    duplicate_frames = 0

    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = find_image(image_dir, label_path.stem)
        if image_path is None:
            missing_images += 1
            continue

        frame_key = source_frame_key(label_path)
        if frame_key in seen_frames:
            duplicate_frames += 1
            continue

        try:
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                duplicate_frames += 1
                continue
            with Image.open(image_path) as image:
                image_width, image_height = image.size
        except (OSError, ValueError):
            invalid_rows += 1
            continue

        seen_frames.add(frame_key)
        seen_hashes.add(digest)

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                invalid_rows += 1
                continue
            try:
                class_id = int(parts[0])
                center_x, center_y, norm_width, norm_height = map(float, parts[1:])
            except ValueError:
                invalid_rows += 1
                continue

            if not 0 <= class_id < len(CLASS_NAMES):
                invalid_rows += 1
                continue
            if not (
                0 < center_x < 1
                and 0 < center_y < 1
                and 0 < norm_width <= 1
                and 0 < norm_height <= 1
            ):
                invalid_rows += 1
                continue

            width_px = norm_width * image_width
            height_px = norm_height * image_height
            short_side = min(width_px, height_px)
            area = width_px * height_px
            aspect_ratio = max(width_px, height_px) / max(short_side, 1e-9)
            item = stats[class_id]

            for threshold in THRESHOLDS:
                if short_side >= threshold:
                    item["boxes"][threshold] += 1
                    item["images"][threshold].add(image_path.name)

            if (
                short_side >= QUALITY_MIN_SIDE
                and area >= QUALITY_MIN_AREA
                and aspect_ratio <= QUALITY_MAX_ASPECT_RATIO
            ):
                item["quality_boxes"] += 1
                item["quality_images"].add(image_path.name)

    print(
        f"{split}: eksik görüntü={missing_images}, geçersiz satır={invalid_rows}, "
        f"tekilleştirme nedeniyle atlanan dosya={duplicate_frames}"
    )
    return stats


def main() -> None:
    if not ROOT.is_dir():
        raise FileNotFoundError(f"DEEPECOMAR klasörü bulunamadı: {ROOT}")

    all_stats = {split: analyze_split(split) for split in ("train", "valid")}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = ["class_id", "class", "split"]
    for threshold in THRESHOLDS:
        fields.extend([f"boxes_min_side_{threshold}px", f"unique_images_min_side_{threshold}px"])
    fields.extend(
        [
            "boxes_quality_filter",
            "unique_images_quality_filter",
            "quality_filter_definition",
        ]
    )

    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "valid"):
            for class_id, class_name in enumerate(CLASS_NAMES):
                item = all_stats[split].get(class_id, empty_stats())
                row = {"class_id": class_id, "class": class_name, "split": split}
                for threshold in THRESHOLDS:
                    row[f"boxes_min_side_{threshold}px"] = item["boxes"][threshold]
                    row[f"unique_images_min_side_{threshold}px"] = len(item["images"][threshold])
                row["boxes_quality_filter"] = item["quality_boxes"]
                row["unique_images_quality_filter"] = len(item["quality_images"])
                row["quality_filter_definition"] = (
                    f"short_side>={QUALITY_MIN_SIDE}px; area>={QUALITY_MIN_AREA}px2; "
                    f"aspect_ratio<={QUALITY_MAX_ASPECT_RATIO}"
                )
                writer.writerow(row)

    print("\nTEKİLLEŞTİRİLMİŞ ADAY SAYILARI")
    print("Sayılar nesne kutusu ve benzersiz kaynak görüntü olarak ayrı verilmiştir.")
    print("Kalite filtresi: kısa kenar >=80 px, alan >=12000 px2, en-boy oranı <=3.0")
    header = (
        f"{'Sınıf':27} {'Bölüm':6} {'>=48 kutu':>10} {'>=80 kutu':>10} "
        f"{'>=100 kutu':>11} {'Filtre kutu':>12} {'Filtre img':>11}"
    )
    print(header)
    print("-" * len(header))
    for class_id, class_name in enumerate(CLASS_NAMES):
        for split in ("train", "valid"):
            item = all_stats[split].get(class_id, empty_stats())
            print(
                f"{class_name[:27]:27} {split:6} "
                f"{item['boxes'][48]:10d} {item['boxes'][80]:10d} "
                f"{item['boxes'][100]:11d} {item['quality_boxes']:12d} "
                f"{len(item['quality_images']):11d}"
            )

    print(f"\nAyrıntılı rapor: {OUTPUT}")
    print("Bu araç yalnızca analiz raporu üretir; görüntüleri veya etiketleri değiştirmez.")


if __name__ == "__main__":
    main()

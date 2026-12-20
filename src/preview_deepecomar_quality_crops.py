from __future__ import annotations

import hashlib
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("dataset/raw/deepecomar/DEEPECOMAR_DATASET_YOLO")
OUT = Path("outputs/deepecomar_quality_preview")

CLASS_NAMES = [
    "Afish poly", "Chromis chromis", "Coris julis", "Dentex dentex",
    "Diplodus annularis", "Diplodus puntazzo", "Diplodus sargus",
    "Diplodus sp-", "Diplodus vulgaris", "Epinephelus marginatus",
    "Lithognathus mormyrus", "Mugilidae prob Chelon", "Mullus sp-",
    "Oblada melanura", "Pomatous salator", "Sarpa salpa",
    "Seriola dumerilii", "Serranus cabrilla", "Serranus scriba",
    "Sparus aurata", "Sphyraena sp-", "Symphodus sp-",
    "labrid unid-", "small", "taca",
]

MIN_SIDE = 80
MIN_AREA = 12_000
MAX_ASPECT_RATIO = 3.0
MARGIN_RATIO = 0.18

EXCLUDED_CLASSES = {23, 24}  # small ve taca
TRAIN_PER_CLASS = 3
VALID_PER_CLASS = 2
COLUMNS = 4
TILE_W, TILE_H = 300, 240
SEED = 42

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def source_frame_key(path: Path) -> str:
    return re.sub(r"\.rf\.[^.]+$", "", path.stem)


def find_image(image_dir: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    matches = sorted(image_dir.glob(stem + ".*"))
    return matches[0] if matches else None


def collect_candidates(split: str):
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Eksik klasör: {image_dir} veya {label_dir}"
        )

    # Her sınıf için farklı kaynak görüntülerden örnekler.
    candidates = defaultdict(dict)
    box_counts = defaultdict(int)

    seen_frames = set()
    seen_hashes = set()
    missing_images = 0
    invalid_rows = 0

    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = find_image(image_dir, label_path.stem)

        if image_path is None:
            missing_images += 1
            continue

        frame_key = source_frame_key(label_path)

        if frame_key in seen_frames:
            continue

        try:
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()

            if digest in seen_hashes:
                continue

            with Image.open(image_path) as image:
                image_width, image_height = image.size

        except (OSError, ValueError):
            invalid_rows += 1
            continue

        seen_frames.add(frame_key)
        seen_hashes.add(digest)

        image_candidates = {}

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()

            if len(parts) != 5:
                invalid_rows += 1
                continue

            try:
                class_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                invalid_rows += 1
                continue

            if not 0 <= class_id < len(CLASS_NAMES):
                invalid_rows += 1
                continue

            if class_id in EXCLUDED_CLASSES:
                continue

            if not (
                0 < cx < 1 and 0 < cy < 1
                and 0 < bw <= 1 and 0 < bh <= 1
            ):
                invalid_rows += 1
                continue

            box_width = bw * image_width
            box_height = bh * image_height
            short_side = min(box_width, box_height)
            area = box_width * box_height
            aspect_ratio = max(box_width, box_height) / max(short_side, 1e-9)

            if (
                short_side < MIN_SIDE
                or area < MIN_AREA
                or aspect_ratio > MAX_ASPECT_RATIO
            ):
                continue

            box_counts[class_id] += 1

            # Aynı sınıfın aynı görüntüsünden galeride tek örnek.
            image_candidates.setdefault(
                class_id,
                (image_path, (cx, cy, bw, bh), frame_key)
            )

        for class_id, candidate in image_candidates.items():
            candidates[class_id].setdefault(frame_key, candidate)

    print(f"\n{split.upper()} kalite filtresi:")
    print(f"Eksik görüntü: {missing_images}")
    print(f"Geçersiz etiket satırı: {invalid_rows}")
    print("\nSınıf | Geçen kutu | Farklı görüntü")

    for class_id, class_name in enumerate(CLASS_NAMES):
        if class_id in EXCLUDED_CLASSES:
            continue

        count = len(candidates[class_id])
        boxes = box_counts[class_id]

        if count or boxes:
            print(f"{class_name:27} | {boxes:5} | {count:5}")

    return candidates


def make_tiles(split: str, candidates, limit: int):
    tiles = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        if class_id in EXCLUDED_CLASSES:
            continue

        items = list(candidates[class_id].values())
        items.sort(key=lambda item: item[2])

        rng = random.Random(SEED + class_id * 101 + (split == "valid"))
        chosen = rng.sample(items, min(limit, len(items)))

        for index, (image_path, box, _frame_key) in enumerate(chosen, 1):
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                width, height = image.size

                cx, cy, bw, bh = box
                box_width = bw * width
                box_height = bh * height

                margin_x = box_width * MARGIN_RATIO
                margin_y = box_height * MARGIN_RATIO

                x1 = max(0, math.floor(cx * width - box_width / 2 - margin_x))
                y1 = max(0, math.floor(cy * height - box_height / 2 - margin_y))
                x2 = min(width, math.ceil(cx * width + box_width / 2 + margin_x))
                y2 = min(height, math.ceil(cy * height + box_height / 2 + margin_y))

                crop = image.crop((x1, y1, x2, y2))

                caption = (
                    f"{class_name} | {crop.width}x{crop.height} | "
                    f"{split} #{index}"
                )
                tiles.append((crop.copy(), caption))

    return tiles


def save_contact_sheet(tiles, path: Path):
    if not tiles:
        print(f"Önizleme oluşturulmadı, uygun örnek yok: {path}")
        return

    rows = math.ceil(len(tiles) / COLUMNS)
    sheet = Image.new(
        "RGB",
        (COLUMNS * TILE_W, rows * TILE_H),
        "#eeeeee"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, (crop, caption) in enumerate(tiles):
        col = index % COLUMNS
        row = index // COLUMNS

        x = col * TILE_W
        y = row * TILE_H

        preview = crop.copy()
        preview.thumbnail((TILE_W - 16, TILE_H - 52))

        px = x + (TILE_W - preview.width) // 2
        py = y + 6 + (TILE_H - 52 - preview.height) // 2

        sheet.paste(preview, (px, py))
        draw.text(
            (x + 7, y + TILE_H - 40),
            caption[:48],
            fill="black",
            font=font
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)
    print(f"\nKaydedildi: {path} ({len(tiles)} kırpım)")


def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"DEEPECOMAR klasörü bulunamadı: {ROOT}")

    train = collect_candidates("train")
    valid = collect_candidates("valid")

    train_tiles = make_tiles("train", train, TRAIN_PER_CLASS)
    valid_tiles = make_tiles("valid", valid, VALID_PER_CLASS)

    save_contact_sheet(
        train_tiles,
        OUT / "train_quality_preview.jpg"
    )
    save_contact_sheet(
        valid_tiles,
        OUT / "valid_quality_preview.jpg"
    )

    print("\nTamamlandı. Kaynak veri seti değiştirilmedi.")
    print("Bu dosyalar yalnızca görsel kalite kontrolü içindir.")


if __name__ == "__main__":
    main()

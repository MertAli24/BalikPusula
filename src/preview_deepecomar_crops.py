from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("dataset/raw/deepecomar/DEEPECOMAR_DATASET_YOLO")
OUT = Path("outputs/deepecomar_crop_preview")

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

# Preview only. These crops are not added to any training dataset.
SELECTED = {
    16: "Seriola dumerilii (akya)",
    19: "Sparus aurata (çipura)",
    6: "Diplodus sargus",
    1: "Chromis chromis",
}

MIN_SIDE_PX = 32
MARGIN_RATIO = 0.18
TRAIN_PER_CLASS = 4
VALID_PER_CLASS = 2
TILE_SIZE = (240, 190)
COLUMNS = 4


def source_frame_key(path: Path) -> str:
    """Remove the Roboflow .rf.<hash> suffix to identify repeated source frames."""
    return re.sub(r"\.rf\.[^.]+$", "", path.stem)


def locate_image(image_dir: Path, stem: str) -> Path | None:
    matches = sorted(image_dir.glob(stem + ".*"))
    return matches[0] if matches else None


def collect_candidates(split: str) -> dict[int, list[tuple[Path, tuple[float, ...], str]]]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"
    result = {class_id: [] for class_id in SELECTED}
    seen_frames: set[str] = set()
    seen_hashes: set[str] = set()

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Eksik klasör: {image_dir} veya {label_dir}")

    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = locate_image(image_dir, label_path.stem)
        if image_path is None:
            continue

        frame_key = source_frame_key(label_path)
        if frame_key in seen_frames:
            continue

        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            continue

        try:
            with Image.open(image_path) as image:
                image_width, image_height = image.size
        except OSError:
            continue

        seen_frames.add(frame_key)
        seen_hashes.add(digest)

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                class_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                continue
            if class_id not in SELECTED:
                continue

            box_width = bw * image_width
            box_height = bh * image_height
            if min(box_width, box_height) < MIN_SIDE_PX:
                continue
            if not (0 < cx < 1 and 0 < cy < 1 and 0 < bw <= 1 and 0 < bh <= 1):
                continue
            result[class_id].append((image_path, (cx, cy, bw, bh), frame_key))

    return result


def make_tiles(split: str, candidates: dict[int, list[tuple[Path, tuple[float, ...], str]]], limit: int) -> list[tuple[Image.Image, str]]:
    tiles: list[tuple[Image.Image, str]] = []
    for class_id, display_name in SELECTED.items():
        chosen = candidates[class_id][:limit]
        for index, (image_path, box, _frame_key) in enumerate(chosen, start=1):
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
                caption = f"{display_name} | {crop.width}x{crop.height} | {split} #{index}"
                tiles.append((crop.copy(), caption))
    return tiles


def save_contact_sheet(tiles: list[tuple[Image.Image, str]], path: Path) -> None:
    if not tiles:
        print(f"Önizleme için uygun kırpım bulunamadı: {path}")
        return

    rows = math.ceil(len(tiles) / COLUMNS)
    cell_w, cell_h = TILE_SIZE
    sheet = Image.new("RGB", (COLUMNS * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("Arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()

    for index, (crop, caption) in enumerate(tiles):
        column = index % COLUMNS
        row = index // COLUMNS
        x = column * cell_w
        y = row * cell_h
        preview = Image.new("RGB", (cell_w - 12, cell_h - 42), "#eeeeee")
        crop.thumbnail(preview.size)
        px = (preview.width - crop.width) // 2
        py = (preview.height - crop.height) // 2
        preview.paste(crop, (px, py))
        sheet.paste(preview, (x + 6, y + 6))
        draw.text((x + 6, y + cell_h - 30), caption[:38], fill="black", font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)
    print(f"Önizleme kaydedildi: {path} ({len(tiles)} kırpım)")


def main() -> None:
    if not ROOT.is_dir():
        raise FileNotFoundError(f"DEEPECOMAR klasörü bulunamadı: {ROOT}")

    train = collect_candidates("train")
    valid = collect_candidates("valid")

    print("32 piksel kısa kenar filtresi ve kaynak-kare tekilleştirmesi sonrası adaylar:")
    for class_id, display_name in SELECTED.items():
        print(
            f"{display_name}: train={len(train[class_id])}, "
            f"valid={len(valid[class_id])}"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    save_contact_sheet(
        make_tiles("train", train, TRAIN_PER_CLASS),
        OUT / "train_crop_preview.jpg",
    )
    save_contact_sheet(
        make_tiles("valid", valid, VALID_PER_CLASS),
        OUT / "valid_crop_preview.jpg",
    )
    print("Kaynak görüntüler ve etiketler değiştirilmedi.")
    print("Bu aşama yalnızca önizleme oluşturur; eğitim verisi üretmez.")


if __name__ == "__main__":
    main()

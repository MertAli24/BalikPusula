import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

MANIFEST = Path("outputs/deepecomar_quality_preview/preview_manifest.csv")
OUT = Path("outputs/deepecomar_quality_preview/full_frames")

COLS = 4
CELL_W = 360
CELL_H = 230
IMAGE_W = 330
IMAGE_H = 170

def main():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest bulunamadı: {MANIFEST}")

    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    font = ImageFont.load_default()
    OUT.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid"):
        selected = [r for r in rows if r["split"] == split]
        count = len(selected)
        total_rows = math.ceil(count / COLS)

        sheet = Image.new(
            "RGB",
            (COLS * CELL_W, total_rows * CELL_H),
            "#eeeeee"
        )
        draw = ImageDraw.Draw(sheet)

        for index, row in enumerate(selected):
            col = index % COLS
            grid_row = index // COLS
            x = col * CELL_W
            y = grid_row * CELL_H

            image_path = Path(row["image_path"])

            with Image.open(image_path) as source:
                original = source.convert("RGB")
                original_w, original_h = original.size
                thumb = ImageOps.contain(
                    original,
                    (IMAGE_W, IMAGE_H),
                    method=Image.Resampling.LANCZOS
                )

            # Görüntüyü hücre içinde ortala.
            px = x + (CELL_W - thumb.width) // 2
            py = y + 28 + (IMAGE_H - thumb.height) // 2

            # Yalnızca incelenen balığın YOLO kutusunu çiz.
            overlay = thumb.copy()
            box_draw = ImageDraw.Draw(overlay)

            cx = float(row["box_cx"])
            cy = float(row["box_cy"])
            bw = float(row["box_width"])
            bh = float(row["box_height"])

            x1 = (cx - bw / 2) * thumb.width
            y1 = (cy - bh / 2) * thumb.height
            x2 = (cx + bw / 2) * thumb.width
            y2 = (cy + bh / 2) * thumb.height

            box_draw.rectangle(
                (x1, y1, x2, y2),
                outline=(255, 35, 35),
                width=3
            )

            sheet.paste(overlay, (px, py))

            title = (
                f'{row["class_name"]} | #{row["sample_index"]}'
                f' | {original_w}x{original_h}'
            )
            draw.text(
                (x + 7, y + 5),
                title[:52],
                fill="black",
                font=font
            )

            draw.text(
                (x + 7, y + CELL_H - 24),
                image_path.name[:48],
                fill="#333333",
                font=font
            )

        output = OUT / f"{split}_full_frames.jpg"
        sheet.save(output, quality=94)

        print(f"{split.upper()}: {count} görüntü")
        print(f"Kaydedildi: {output}")

    print("\nTam kare galerileri hazır.")
    print("Kırmızı dikdörtgenler hedef YOLO etiket kutularıdır.")
    print("Orijinal görüntüler ve etiketler değiştirilmedi.")

if __name__ == "__main__":
    main()

import csv
import math
import random
from pathlib import Path
from PIL import Image

from preview_deepecomar_quality_crops import (
    ROOT, OUT, CLASS_NAMES, EXCLUDED_CLASSES,
    SEED, TRAIN_PER_CLASS, VALID_PER_CLASS,
    MARGIN_RATIO, collect_candidates,
)

def main():
    rows = []

    for split, limit in (
        ("train", TRAIN_PER_CLASS),
        ("valid", VALID_PER_CLASS),
    ):
        candidates = collect_candidates(split)

        for class_id, class_name in enumerate(CLASS_NAMES):
            if class_id in EXCLUDED_CLASSES:
                continue

            items = list(candidates[class_id].values())
            items.sort(key=lambda item: item[2])

            rng = random.Random(
                SEED + class_id * 101 + (split == "valid")
            )
            chosen = rng.sample(items, min(limit, len(items)))

            for sample_index, (image_path, box, frame_key) in enumerate(
                chosen, start=1
            ):
                with Image.open(image_path) as image:
                    width, height = image.size

                cx, cy, bw, bh = box
                box_width = bw * width
                box_height = bh * height

                margin_x = box_width * MARGIN_RATIO
                margin_y = box_height * MARGIN_RATIO

                x1 = max(0, math.floor(
                    cx * width - box_width / 2 - margin_x
                ))
                y1 = max(0, math.floor(
                    cy * height - box_height / 2 - margin_y
                ))
                x2 = min(width, math.ceil(
                    cx * width + box_width / 2 + margin_x
                ))
                y2 = min(height, math.ceil(
                    cy * height + box_height / 2 + margin_y
                ))

                label_path = ROOT / split / "labels" / (
                    image_path.stem + ".txt"
                )

                rows.append({
                    "split": split,
                    "class_id": class_id,
                    "class_name": class_name,
                    "sample_index": sample_index,
                    "frame_key": frame_key,
                    "image_path": image_path.as_posix(),
                    "label_path": label_path.as_posix(),
                    "image_width": width,
                    "image_height": height,
                    "crop_width": x2 - x1,
                    "crop_height": y2 - y1,
                    "box_cx": cx,
                    "box_cy": cy,
                    "box_width": bw,
                    "box_height": bh,
                })

    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "preview_manifest.csv"

    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nMANIFEST OLUŞTURULDU")
    print("Toplam örnek:", len(rows))
    print("Dosya:", output)

    print("\nÖRNEK DAĞILIMI:")
    for split in ("train", "valid"):
        selected = [r for r in rows if r["split"] == split]
        print(split, len(selected))

    print("\nİLK 10 KAYIT:")
    for row in rows[:10]:
        print(
            row["split"],
            row["class_name"],
            f'#{row["sample_index"]}',
            row["image_path"],
        )

if __name__ == "__main__":
    main()

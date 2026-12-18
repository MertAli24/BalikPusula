from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import re
import random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/raw/deepecomar/DEEPECOMAR_DATASET_YOLO"
OUTPUT = ROOT / "outputs/deepecomar_annotations_preview.png"

random.seed(42)

# data.yaml içerisindeki sınıf isimlerini oku.
yaml_text = (DATA / "data.yaml").read_text(encoding="utf-8")

match = re.search(
    r"(?ms)^names:\s*\[(.*?)\]\s*(?=^roboflow:)",
    yaml_text
)

if not match:
    raise ValueError("data.yaml sinif isimleri okunamadi.")

classes = [
    name.strip()
    for name in match.group(1).replace("\n", " ").split(",")
]

# Özellikle Akya ve yeterli veriye sahip diğer sınıflar.
target_ids = [16, 1, 6, 13, 0, 4, 8, 14]

selected = []
used_sources = set()

for class_id in target_ids:
    candidates = []

    for split in ["train", "valid"]:
        image_root = DATA / split / "images"
        label_root = DATA / split / "labels"

        for image_path in sorted(image_root.iterdir()):
            if image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            label_path = label_root / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()

            if any(
                line.split() and line.split()[0] == str(class_id)
                for line in lines
            ):
                source_key = image_path.stem.split(".rf.")[0]

                if source_key not in used_sources:
                    candidates.append(
                        (image_path, label_path, split, source_key)
                    )

    if not candidates:
        print("Ornek bulunamadi:", classes[class_id])
        continue

    item = random.choice(candidates)
    selected.append((class_id, *item))
    used_sources.add(item[3])

if not selected:
    raise RuntimeError("Gorsellestirilecek ornek bulunamadi.")

fig, axes = plt.subplots(
    4, 2,
    figsize=(16, 19)
)

axes = axes.flatten()

for ax, item in zip(axes, selected):
    class_id, image_path, label_path, split, source_key = item

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    width, height = image.size

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            continue

        cid, cx, cy, bw, bh = parts
        cid = int(cid)

        cx, cy, bw, bh = map(
            float, [cx, cy, bw, bh]
        )

        x1 = max(0, int((cx - bw / 2) * width))
        y1 = max(0, int((cy - bh / 2) * height))
        x2 = min(width - 1, int((cx + bw / 2) * width))
        y2 = min(height - 1, int((cy + bh / 2) * height))

        # İncelediğimiz türü kırmızı,
        # diğer balıkları sarı göster.
        color = (255, 50, 50) if cid == class_id else (255, 220, 0)

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=3 if cid == class_id else 2
        )

        if bw * width > 20 and bh * height > 12:
            draw.text(
                (x1, max(0, y1 - 13)),
                classes[cid],
                fill=color,
                stroke_width=1,
                stroke_fill=(0, 0, 0)
            )

    ax.imshow(image)
    ax.set_title(
        f"{classes[class_id]} | {split.upper()}\n"
        f"{image_path.name}",
        fontsize=9
    )
    ax.axis("off")

for ax in axes[len(selected):]:
    ax.axis("off")

plt.suptitle(
    "DEEPECOMAR - YOLO BALIK TESPIT ETIKETLERI",
    fontsize=16
)
plt.tight_layout()
plt.savefig(OUTPUT, dpi=140, bbox_inches="tight")
plt.close()

print("Gorsel hazir:", OUTPUT)
print("Gosterilen ornek sayisi:", len(selected))

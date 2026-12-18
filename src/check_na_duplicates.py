from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import cv2
import hashlib
import csv

ROOT = Path(__file__).resolve().parents[1]
NA_ROOT = ROOT / "dataset/raw/source/NA_Fish_Dataset"
OUT = ROOT / "outputs/na_duplicate_candidates.csv"

EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def phash(img):
    arr = np.asarray(
        img.convert("L").resize((32, 32)),
        dtype=np.float32
    )
    dct = cv2.dct(arr)
    low = dct[:8, :8]
    median = np.median(low.flatten()[1:])

    value = 0
    for bit in (low.flatten() > median):
        value = (value << 1) | int(bit)

    return value

def get_hashes(path):
    with Image.open(path) as img:
        original = img.convert("RGB")

    hashes = []

    for base in [original, ImageOps.mirror(original)]:
        for angle in [0, 90, 180, 270]:
            rotated = base.rotate(angle, expand=True)
            hashes.append(phash(rotated))

    return hashes

def main():
    rows = []

    classes = sorted(
        p for p in NA_ROOT.iterdir() if p.is_dir()
    )

    for folder in classes:
        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXT
        )

        print(f"\n{folder.name}: {len(images)} fotoğraf")

        data = {}
        exact = {}

        for path in images:
            try:
                data[path] = get_hashes(path)

                digest = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                exact.setdefault(digest, []).append(path.name)

            except Exception as error:
                print("Okunamadi:", path.name, error)

        exact_count = sum(
            len(names) - 1
            for names in exact.values()
            if len(names) > 1
        )

        strong = 0
        possible = 0

        files = list(data)

        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                a, b = files[i], files[j]

                distance = min(
                    (x ^ y).bit_count()
                    for x in data[a]
                    for y in data[b]
                )

                if distance <= 4:
                    strong += 1

                if distance <= 8:
                    possible += 1
                    rows.append({
                        "class": folder.name,
                        "image_1": a.name,
                        "image_2": b.name,
                        "distance": distance
                    })

        print("Birebir dosya tekrarı:", exact_count)
        print("Güçlü benzer çift:", strong)
        print("İncelenecek aday çift:", possible)

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class", "image_1", "image_2", "distance"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nKontrol tamamlandı.")
    print("Rapor:", OUT)

if __name__ == "__main__":
    main()

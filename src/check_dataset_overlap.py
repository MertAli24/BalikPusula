from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import cv2
import csv
import re

ROOT = Path(__file__).resolve().parents[1]
FISH_ROOT = ROOT / "dataset/raw/source/Fish_Dataset/Fish_Dataset"
NA_ROOT = ROOT / "dataset/raw/source/NA_Fish_Dataset"
OUT = ROOT / "outputs/dataset_overlap_audit.csv"

EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def normalize(name):
    name = name.lower().replace("hourse", "horse")
    return re.sub(r"[^a-z0-9]", "", name)

def phash(image):
    pixels = np.asarray(
        image.convert("L").resize((32, 32)),
        dtype=np.float32
    )
    dct = cv2.dct(pixels)
    low = dct[:8, :8]
    median = np.median(low.flatten()[1:])
    bits = low.flatten() > median

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value

def variants(image):
    mirrored = ImageOps.mirror(image)
    return [
        image,
        image.transpose(Image.Transpose.ROTATE_90),
        image.transpose(Image.Transpose.ROTATE_180),
        image.transpose(Image.Transpose.ROTATE_270),
        mirrored,
        mirrored.transpose(Image.Transpose.ROTATE_90),
        mirrored.transpose(Image.Transpose.ROTATE_180),
        mirrored.transpose(Image.Transpose.ROTATE_270),
    ]

def get_images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXT
    )

def main():
    rows = []

    fish_classes = sorted(
        p for p in FISH_ROOT.iterdir() if p.is_dir()
    )

    na_classes = {
        normalize(p.name): p
        for p in NA_ROOT.iterdir() if p.is_dir()
    }

    for class_folder in fish_classes:
        name = class_folder.name

        normal_folders = [
            p for p in class_folder.iterdir()
            if p.is_dir() and "gt" not in p.name.lower()
        ]

        if not normal_folders:
            continue

        fish_files = get_images(normal_folders[0])
        na_folder = na_classes.get(normalize(name))

        if na_folder is None:
            print(f"{name}: NA klasoru bulunamadi")
            continue

        na_files = get_images(na_folder)

        print(f"\n{name}: kontrol ediliyor...")

        fish_hashes = []
        for path in fish_files:
            try:
                with Image.open(path) as img:
                    fish_hashes.append(
                        (phash(img), path.name)
                    )
            except Exception:
                continue

        if not fish_hashes:
            continue

        values = [item[0] for item in fish_hashes]
        matches = []

        for na_path in na_files:
            try:
                with Image.open(na_path) as img:
                    image_variants = variants(img.copy())

                best_distance = 65
                best_name = ""

                for variant in image_variants:
                    h = phash(variant)

                    for fish_hash, fish_name in fish_hashes:
                        distance = (h ^ fish_hash).bit_count()

                        if distance < best_distance:
                            best_distance = distance
                            best_name = fish_name

                matches.append(best_distance)

                rows.append({
                    "class": name,
                    "na_image": na_path.name,
                    "closest_fish_image": best_name,
                    "phash_distance": best_distance
                })

            except Exception as error:
                print(f"  Okunamadi: {na_path.name} - {error}")

        close = sum(d <= 6 for d in matches)
        possible = sum(6 < d <= 12 for d in matches)

        print(f"  NA fotoğrafı: {len(matches)}")
        print(f"  Güçlü benzerlik adayı (0-6): {close}")
        print(f"  Olası benzerlik (7-12): {possible}")

    if rows:
        with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print("\n" + "=" * 50)
    print("BENZERLIK KONTROLU TAMAMLANDI")
    print("Rapor:", OUT)
    print("Toplam incelenen NA fotografi:", len(rows))
    print("=" * 50)
    print("Not: pHash sonuçları benzerlik adaylarıdır,")
    print("tek başına kesin kopya kanıtı değildir.")

if __name__ == "__main__":
    main()

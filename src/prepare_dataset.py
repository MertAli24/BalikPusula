from pathlib import Path
from PIL import Image
import csv
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "dataset/raw/source"

FISH_ROOT = DATASET_ROOT / "Fish_Dataset/Fish_Dataset"
NA_ROOT = DATASET_ROOT / "NA_Fish_Dataset"

OUTPUT_ROOT = PROJECT_ROOT / "outputs"
OUTPUT_ROOT.mkdir(exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def normalize_name(name):
    name = name.lower()
    name = name.replace("hourse", "horse")
    return re.sub(r"[^a-z0-9]", "", name)


def get_images(folder):
    if not folder.exists():
        return []

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def get_image_size(path):
    try:
        with Image.open(path) as img:
            return f"{img.width}x{img.height}"
    except Exception:
        return "Okunamadi"


def main():
    print("=" * 60)
    print("BALIKPUSULA - VERI SETI ANALIZI")
    print("=" * 60)

    if not FISH_ROOT.exists():
        raise FileNotFoundError(f"Veri seti bulunamadi: {FISH_ROOT}")

    if not NA_ROOT.exists():
        raise FileNotFoundError(f"NA veri seti bulunamadi: {NA_ROOT}")

    classes = sorted(
        p for p in FISH_ROOT.iterdir() if p.is_dir()
    )

    na_classes = [
        p for p in NA_ROOT.iterdir() if p.is_dir()
    ]

    report = []

    total_fish = 0
    total_masks = 0
    total_na = 0

    for class_folder in classes:
        class_name = class_folder.name

        normal_folders = [
            p for p in class_folder.iterdir()
            if p.is_dir() and "gt" not in p.name.lower()
        ]

        mask_folders = [
            p for p in class_folder.iterdir()
            if p.is_dir() and "gt" in p.name.lower()
        ]

        fish_images = [
            image
            for folder in normal_folders
            for image in get_images(folder)
        ]

        mask_images = [
            image
            for folder in mask_folders
            for image in get_images(folder)
        ]

        fish_names = {p.name for p in fish_images}
        mask_names = {p.name for p in mask_images}

        matched = len(fish_names & mask_names)

        matching_na = [
            p for p in na_classes
            if normalize_name(p.name) == normalize_name(class_name)
        ]

        na_images = (
            get_images(matching_na[0])
            if matching_na else []
        )

        fish_size = (
            get_image_size(fish_images[0])
            if fish_images else "Yok"
        )

        na_size = (
            get_image_size(na_images[0])
            if na_images else "Yok"
        )

        print(f"\nTUR: {class_name}")
        print(f"  Balik goruntusu: {len(fish_images)}")
        print(f"  GT maskesi: {len(mask_images)}")
        print(f"  Eslesen maske: {matched}")
        print(f"  NA goruntusu: {len(na_images)}")
        print(f"  Ornek boyut: {fish_size}")
        print(f"  NA ornek boyut: {na_size}")

        total_fish += len(fish_images)
        total_masks += len(mask_images)
        total_na += len(na_images)

        report.append({
            "class": class_name,
            "fish_images": len(fish_images),
            "ground_truth_masks": len(mask_images),
            "matched_masks": matched,
            "na_images": len(na_images),
            "fish_image_size": fish_size,
            "na_image_size": na_size
        })

    report_path = OUTPUT_ROOT / "dataset_audit.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=report[0].keys()
        )
        writer.writeheader()
        writer.writerows(report)

    print("\n" + "=" * 60)
    print("GENEL SONUC")
    print("=" * 60)

    print(f"Sinif sayisi: {len(classes)}")
    print(f"Balik goruntusu: {total_fish}")
    print(f"GT maskesi: {total_masks}")
    print(f"NA goruntusu: {total_na}")
    print(f"\nCSV raporu: {report_path}")
    print("\nANALIZ TAMAMLANDI!")


if __name__ == "__main__":
    main()

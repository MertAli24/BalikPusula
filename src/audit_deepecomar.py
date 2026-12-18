import argparse
import csv
import hashlib
import re
import statistics
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
TARGET_SPECIES = "Seriola dumerilii"


def parse_class_names(yaml_text):
    match = re.search(r"(?ms)^names:\s*\[(.*?)\]", yaml_text)
    if match is None:
        raise ValueError("data.yaml içinde sınıf isimleri okunamadı.")

    names = [
        item.strip().strip("\"'")
        for item in match.group(1).replace("\n", " ").split(",")
        if item.strip()
    ]

    if not names:
        raise ValueError("data.yaml içinde sınıf listesi boş.")

    return names


def find_split_and_label_path(image_name):
    image_path = PurePosixPath(image_name)
    parts = list(image_path.parts)

    for index, part in enumerate(parts):
        if part == "images" and index > 0 and parts[index - 1] in {"train", "valid"}:
            split = parts[index - 1]
            label_parts = parts.copy()
            label_parts[index] = "labels"
            label_path = PurePosixPath(*label_parts).with_suffix(".txt")
            return split, str(label_path)

    return None, None


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="DEEPECOMAR veri seti kalite ve veri sızıntısı analizi"
    )
    parser.add_argument(
        "zip_path",
        type=Path,
        help="DEEPECOMAR veri seti ZIP dosyasının yolu",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="CSV raporunun kaydedileceği klasör (varsayılan: outputs)",
    )
    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()

    zip_path = args.zip_path.expanduser()
    output_dir = args.output_dir.expanduser()

    if not zip_path.is_file():
        parser.error(f"ZIP dosyası bulunamadı: {zip_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("DEEPECOMAR - KALİTE VE VERİ SIZINTISI KONTROLÜ")
    print("=" * 65)

    try:
        archive = ZipFile(zip_path)
    except BadZipFile as exc:
        parser.error(f"Geçerli bir ZIP dosyası değil: {zip_path} ({exc})")

    with archive as z:
        names = z.namelist()
        yaml_files = [name for name in names if name.endswith("data.yaml")]

        if not yaml_files:
            raise FileNotFoundError("ZIP arşivinde data.yaml dosyası bulunamadı.")

        yaml_text = z.read(yaml_files[0]).decode("utf-8")
        classes = parse_class_names(yaml_text)

        annotation_counts = Counter()
        box_widths = defaultdict(list)
        box_heights = defaultdict(list)
        source_groups = defaultdict(list)
        image_hashes = defaultdict(list)
        image_count = Counter()
        annotation_count = Counter()

        matched = 0
        missing_labels = 0
        invalid = 0

        image_files = []
        image_metadata = {}

        for name in names:
            split, label_name = find_split_and_label_path(name)
            if (
                split is not None
                and PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS
            ):
                image_files.append(name)
                image_metadata[name] = (split, label_name)

        if not image_files:
            raise ValueError("ZIP arşivinde train/images veya valid/images altında görsel bulunamadı.")

        print(f"\nSınıf sayısı: {len(classes)}")
        print("\nGörseller inceleniyor...")

        for image_name in image_files:
            split, label_name = image_metadata[image_name]
            image_count[split] += 1

            image_data = z.read(image_name)
            digest = hashlib.sha256(image_data).hexdigest()
            image_hashes[digest].append(image_name)

            image_stem = PurePosixPath(image_name).stem
            source_key = image_stem.split(".rf.")[0]
            source_groups[source_key].append((split, image_name))

            with Image.open(BytesIO(image_data)) as image:
                width, height = image.size

            if label_name not in names:
                missing_labels += 1
                continue

            matched += 1
            label_text = z.read(label_name).decode("utf-8", errors="replace")

            for line in label_text.splitlines():
                values = line.split()
                if not values:
                    continue

                try:
                    if len(values) != 5:
                        raise ValueError("YOLO etiketi beş değer içermeli.")

                    class_id = int(values[0])
                    center_x, center_y, box_width, box_height = map(float, values[1:])

                    coordinates = [center_x, center_y, box_width, box_height]
                    is_invalid = (
                        class_id < 0
                        or class_id >= len(classes)
                        or box_width <= 0
                        or box_height <= 0
                        or not all(0 <= value <= 1 for value in coordinates)
                        or center_x - box_width / 2 < 0
                        or center_y - box_height / 2 < 0
                        or center_x + box_width / 2 > 1
                        or center_y + box_height / 2 > 1
                    )

                    if is_invalid:
                        invalid += 1
                        continue

                    annotation_counts[class_id] += 1
                    annotation_count[split] += 1
                    box_widths[class_id].append(box_width * width)
                    box_heights[class_id].append(box_height * height)

                except (ValueError, IndexError):
                    invalid += 1

        train_keys = {
            key
            for key, records in source_groups.items()
            if any(split == "train" for split, _ in records)
        }
        valid_keys = {
            key
            for key, records in source_groups.items()
            if any(split == "valid" for split, _ in records)
        }
        overlap = train_keys & valid_keys

        repeated_groups = {
            key: records
            for key, records in source_groups.items()
            if len(records) > 1
        }
        exact_duplicates = {
            digest: files
            for digest, files in image_hashes.items()
            if len(files) > 1
        }

        print("\nGÖRÜNTÜ SAYILARI")
        for split in ("train", "valid"):
            print(
                f"{split}: {image_count[split]} görüntü, "
                f"{annotation_count[split]} kutu"
            )

        print("\nETİKET KALİTE KONTROLÜ")
        print("Eşleşen görüntü-etiket:", matched)
        print("Etiketi bulunmayan görüntü:", missing_labels)
        print("Geçersiz kutu veya etiket satırı:", invalid)

        print("\nAYNI KAYNAK KARE KONTROLÜ")
        print("Tekrarlanan kaynak kare grubu:", len(repeated_groups))
        print("Train/Valid arasında ortak kare:", len(overlap))
        print("Birebir aynı dosya grubu:", len(exact_duplicates))

        if overlap:
            print("\nORTAK KARE ÖRNEKLERİ:")
            for key in sorted(overlap)[:10]:
                print(key)

        print("\nSINIF DAĞILIMI VE KUTU BOYUTLARI")
        for class_id, class_name in enumerate(classes):
            widths = box_widths[class_id]
            heights = box_heights[class_id]
            median_width = statistics.median(widths) if widths else 0
            median_height = statistics.median(heights) if heights else 0

            print(
                f"{class_id:02d} | {class_name:25s} | "
                f"{annotation_counts[class_id]:5d} kutu | "
                f"medyan: {median_width:.1f} x {median_height:.1f} px"
            )

        target_class_id = next(
            (
                index
                for index, name in enumerate(classes)
                if name.casefold() == TARGET_SPECIES.casefold()
            ),
            None,
        )

        print(f"\n{TARGET_SPECIES.upper()} ÖZEL KONTROLÜ")
        if target_class_id is None:
            print("Bu tür data.yaml sınıf listesinde bulunamadı.")
        else:
            print("Sınıf ID:", target_class_id)
            print("İşaretleme:", annotation_counts[target_class_id])
            if box_widths[target_class_id]:
                median_width = statistics.median(box_widths[target_class_id])
                median_height = statistics.median(box_heights[target_class_id])
                print(
                    f"Medyan kutu: {median_width:.1f} x "
                    f"{median_height:.1f} px"
                )

        report_path = output_dir / "deepecomar_class_audit.csv"
        with report_path.open("w", newline="", encoding="utf-8") as report_file:
            writer = csv.writer(report_file)
            writer.writerow(
                ["class_id", "class", "objects", "median_width_px", "median_height_px"]
            )

            for class_id, class_name in enumerate(classes):
                widths = box_widths[class_id]
                heights = box_heights[class_id]
                median_width = statistics.median(widths) if widths else 0
                median_height = statistics.median(heights) if heights else 0
                writer.writerow(
                    [
                        class_id,
                        class_name,
                        annotation_counts[class_id],
                        f"{median_width:.2f}",
                        f"{median_height:.2f}",
                    ]
                )

        print(f"\nSınıf raporu: {report_path}")
        print("Test klasörü var mı?:", any("/test/images/" in name for name in names))
        print("\nAnaliz tamamlandı.")


if __name__ == "__main__":
    main()

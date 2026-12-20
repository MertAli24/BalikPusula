from pathlib import Path
from itertools import product
import math
import re

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

MANIFEST = Path("dataset/processed/combined_yolo_v1/manifest.csv")
OUT = Path("outputs/deepecomar_similarity_audit")

PATTERN = re.compile(
    r"vlcsnap-(\d{4}-\d{2}-\d{2})-(\d{2})h(\d{2})m(\d{2})s(\d+)",
    re.IGNORECASE,
)

def parse_time(name):
    match = PATTERN.search(name)
    if not match:
        return None, None

    date, hh, mm, ss, fraction = match.groups()
    seconds = (
        int(hh) * 3600
        + int(mm) * 60
        + int(ss)
        + int(fraction) / 10 ** len(fraction)
    )
    return date, seconds

def image_hashes(path):
    with Image.open(path) as image:
        gray = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )

    dct = cv2.dct(gray)
    low = dct[:8, :8].flatten()[1:]
    median = np.median(low)
    phash = sum(int(value > median) << i for i, value in enumerate(low))

    small = np.asarray(
        Image.fromarray(gray.astype(np.uint8)).resize((9, 8)),
        dtype=np.uint8,
    )
    diff = small[:, 1:] > small[:, :-1]
    dhash = 0
    for i, bit in enumerate(diff.flatten()):
        dhash |= int(bit) << i

    return phash, dhash

def hamming(a, b):
    return (int(a) ^ int(b)).bit_count()

def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    df = pd.read_csv(MANIFEST)
    df = df[
        (df["source"] == "DEEPECOMAR")
        & df["source_image"].str.contains("vlcsnap-", case=False, na=False)
        & df["output_split"].isin(["train", "val"])
    ].copy()

    records = []

    print("Görüntü hashleri hesaplanıyor:", len(df))

    for _, row in df.iterrows():
        path = Path(row["source_image"])
        if not path.is_file():
            continue

        date, seconds = parse_time(path.name)
        if date is None:
            continue

        phash, dhash = image_hashes(path)

        records.append({
            "date": date,
            "seconds": seconds,
            "split": row["output_split"],
            "image": str(path),
            "phash": phash,
            "dhash": dhash,
        })

    pairs = []

    dates = sorted({r["date"] for r in records})

    for date in dates:
        day = [r for r in records if r["date"] == date]
        train = [r for r in day if r["split"] == "train"]
        val = [r for r in day if r["split"] == "val"]

        for a, b in product(train, val):
            pairs.append({
                "date": date,
                "train_image": a["image"],
                "val_image": b["image"],
                "phash_distance": hamming(a["phash"], b["phash"]),
                "dhash_distance": hamming(a["dhash"], b["dhash"]),
                "capture_time_gap_seconds": round(
                    abs(a["seconds"] - b["seconds"]), 3
                ),
            })

    pairs.sort(key=lambda x: (
        x["phash_distance"],
        x["dhash_distance"],
    ))

    OUT.mkdir(parents=True, exist_ok=True)

    csv_path = OUT / "cross_split_similarity_pairs.csv"
    pd.DataFrame(pairs).to_csv(csv_path, index=False)

    print("\n=== KARŞILAŞTIRMA SONUCU ===")
    print("Görüntü sayısı:", len(records))
    print("Train-validation çift sayısı:", len(pairs))

    if pairs:
        for threshold in (5, 8, 10, 15):
            count = sum(
                p["phash_distance"] <= threshold for p in pairs
            )
            print(f"pHash uzaklığı <= {threshold}: {count} çift")

        print("\nEN BENZER 15 ÇİFT:")
        for p in pairs[:15]:
            print(
                f'pHash={p["phash_distance"]:2} '
                f'dHash={p["dhash_distance"]:2} '
                f'gap={p["capture_time_gap_seconds"]:7.3f}s | '
                f'TRAIN={Path(p["train_image"]).name} | '
                f'VAL={Path(p["val_image"]).name}'
            )

    # En yakın 48 çifti iki sayfalık görsel incelemeye hazırla.
    font = ImageFont.load_default()
    top = pairs[:48]

    for page in range(2):
        page_pairs = top[page * 24:(page + 1) * 24]
        if not page_pairs:
            continue

        pair_w = 520
        pair_h = 190
        columns = 2
        rows = math.ceil(len(page_pairs) / columns)

        sheet = Image.new(
            "RGB",
            (columns * pair_w, rows * pair_h),
            "#eeeeee",
        )
        draw = ImageDraw.Draw(sheet)

        for i, pair in enumerate(page_pairs):
            col = i % columns
            row = i // columns
            x = col * pair_w
            y = row * pair_h

            draw.text(
                (x + 5, y + 3),
                f'pHash {pair["phash_distance"]} | '
                f'dHash {pair["dhash_distance"]} | '
                f'{pair["date"]}',
                fill="black",
                font=font,
            )

            for side, field, label in (
                (0, "train_image", "TRAIN"),
                (1, "val_image", "VAL"),
            ):
                image_path = Path(pair[field])
                with Image.open(image_path) as im:
                    thumb = ImageOps.contain(
                        im.convert("RGB"),
                        (250, 140),
                    )

                tx = x + 5 + side * 260
                ty = y + 25

                draw.text(
                    (tx, ty),
                    label + ": " + image_path.name[:27],
                    fill="#333333",
                    font=font,
                )
                sheet.paste(thumb, (tx, ty + 16))

        output = OUT / f"nearest_pairs_{page + 1}.jpg"
        sheet.save(output, quality=93)
        print("Önizleme:", output)

    print("\nCSV:", csv_path)
    print("Not: Küçük hash uzaklığı benzerlik adayıdır;")
    print("tek başına aynı video veya veri sızıntısı kanıtı değildir.")

if __name__ == "__main__":
    main()

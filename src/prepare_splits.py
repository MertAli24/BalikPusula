from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd
import hashlib
import re

ROOT = Path(__file__).resolve().parents[1]

NA_ROOT = ROOT / "dataset/raw/source/NA_Fish_Dataset"
DUPLICATES = ROOT / "outputs/na_duplicate_candidates.csv"

OUTPUT = ROOT / "outputs/data_split.csv"
SUMMARY = ROOT / "outputs/data_split_summary.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def normalize(name):
    name = name.lower().replace("hourse", "horse")
    return re.sub(r"[^a-z0-9]", "", name)


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        if a in self.parent and b in self.parent:
            root_a = self.find(a)
            root_b = self.find(b)

            if root_a != root_b:
                self.parent[root_b] = root_a


def main():
    print("=" * 60)
    print("BALIKPUSULA - VERI BOLME")
    print("=" * 60)

    if not NA_ROOT.exists():
        raise FileNotFoundError("NA_Fish_Dataset bulunamadi.")

    if not DUPLICATES.exists():
        raise FileNotFoundError("Tekrar kontrol raporu bulunamadi.")

    duplicate_df = pd.read_csv(DUPLICATES)

    all_records = []
    removed_duplicates = 0

    class_folders = sorted(
        p for p in NA_ROOT.iterdir() if p.is_dir()
    )

    for class_folder in class_folders:
        class_name = class_folder.name

        images = sorted(
            p for p in class_folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        )

        # Birebir aynı dosyaları yalnızca bir kez tut.
        unique_images = []
        seen_hashes = set()

        for image in images:
            digest = file_hash(image)

            if digest in seen_hashes:
                removed_duplicates += 1
                continue

            seen_hashes.add(digest)
            unique_images.append(image)

        image_names = {p.name for p in unique_images}

        # Benzer fotoğrafları aynı grupta tut.
        uf = UnionFind(image_names)

        class_pairs = duplicate_df[
            duplicate_df["class"].apply(normalize)
            == normalize(class_name)
        ]

        for _, pair in class_pairs.iterrows():
            distance = float(pair["distance"])

            # Güçlü benzerlik adaylarını farklı kümelere ayırma.
            if distance <= 4:
                uf.union(
                    str(pair["image_1"]),
                    str(pair["image_2"])
                )

        root_to_group = {}
        name_to_group = {}

        for name in sorted(image_names):
            root = uf.find(name)

            if root not in root_to_group:
                root_to_group[root] = (
                    f"{normalize(class_name)}_{len(root_to_group):03d}"
                )

            name_to_group[name] = root_to_group[root]

        records = [
            {
                "filepath": str(image),
                "class": class_name,
                "group_id": name_to_group[image.name]
            }
            for image in unique_images
        ]

        if len(set(r["group_id"] for r in records)) < 5:
            raise RuntimeError(
                f"{class_name}: Guvenilir bolme icin grup sayisi yetersiz."
            )

        # Her türü kendi içerisinde 70/15/15 böl.
        df = pd.DataFrame(records)

        splitter1 = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=42
        )

        train_idx, remaining_idx = next(
            splitter1.split(df, groups=df["group_id"])
        )

        remaining = df.iloc[remaining_idx].copy()

        splitter2 = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=43
        )

        val_idx, test_idx = next(
            splitter2.split(
                remaining,
                groups=remaining["group_id"]
            )
        )

        df.loc[df.index[train_idx], "split"] = "train"
        df.loc[remaining.index[val_idx], "split"] = "validation"
        df.loc[remaining.index[test_idx], "split"] = "test"

        all_records.extend(df.to_dict("records"))

    result = pd.DataFrame(all_records)

    # Aynı görsel grubunun farklı kümelere düşmediğini kontrol et.
    group_counts = (
        result.groupby(["class", "group_id"])["split"].nunique()
    )

    if (group_counts > 1).any():
        raise RuntimeError("Veri sizintisi tespit edildi!")

    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    summary = (
        result.groupby(["class", "split"])
        .size()
        .unstack(fill_value=0)
    )

    summary.to_csv(SUMMARY, encoding="utf-8-sig")

    print("\nBirebir tekrar nedeniyle cikarilan dosya:", removed_duplicates)
    print("\nSINIF BAZINDA DAGILIM")
    print(summary.to_string())

    print("\nGENEL DAGILIM")
    print(result["split"].value_counts().to_string())

    print("\nToplam fotoğraf:", len(result))
    print("Ayrı grup sayısı:", result["group_id"].nunique())
    print("\nManifest:", OUTPUT)
    print("Özet:", SUMMARY)
    print("\nVERI BOLME TAMAMLANDI!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit class-name overlap across OBSEA, DEEPECOMAR, and BalikPusula catalog.

This script creates a review report only. It never changes source images,
YOLO labels, model files, or the species catalog.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBSEA_ROOT = ROOT / "dataset/raw/obsea/obsea_dataset_v4.1"
DEEPECOMAR_ROOT = ROOT / "dataset/raw/deepecomar/DEEPECOMAR_DATASET_YOLO"
CATALOG_PATH = ROOT / "catalog/species.json"
OUTPUT_PATH = ROOT / "outputs/dataset_class_mapping_audit.csv"

# Dataset-specific suffixes describe the observation/view, not another taxon.
OBSEA_VARIANT_SUFFIXES = (" (night)", " (back)", " (alev.)", " (m)", " (f)")

# These are not species-level fish classes and should not become classifier labels.
NON_FISH_LABELS = {
    "asteroidea",
    "cranc",
    "delphinus (dead)",
    "diver",
    "gateropodae",
    "octopus vulgaris",
    "posidonia oceanica (shot)",
    "rhizostoma pulmo",
    "chrysaora hysoscella",
}
GENERIC_LABELS = {
    "unknown",
    "unknown sp",
    "sparidae",
    "apogon sp.",
    "scorpaena sp",
    "myliobatidae",
}

# Taxonomic spelling reviewed against ITIS / FishBase: accepted spelling is
# Seriola dumerili; Seriola dumerilii is listed as a synonym/misspelling.
ALIASES = {
    "seriola dumerilii": "seriola dumerili",
}


def norm(value: str) -> str:
    return " ".join(value.strip().lower().split())


def canonical(value: str) -> str:
    value = norm(value)
    return ALIASES.get(value, value)


def base_obsea_name(value: str) -> str:
    value = value.strip()
    lower = value.lower()
    for suffix in OBSEA_VARIANT_SUFFIXES:
        if lower.endswith(suffix):
            return value[: -len(suffix)].strip()
    return value


def read_deepecomar_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?ms)^\s*names:\s*\[(.*?)\]", text)
    if not match:
        raise ValueError("DEEPECOMAR data.yaml içindeki names: [...] alanı okunamadı.")
    names = [" ".join(part.split()) for part in match.group(1).replace("\n", " ").split(",")]
    names = [name for name in names if name]
    if not names:
        raise ValueError("DEEPECOMAR sınıf listesi boş.")
    return names


def count_yolo_labels(root: Path, splits: tuple[str, ...], class_count: int) -> Counter:
    counts: Counter[int] = Counter()
    for split in splits:
        label_dir = root / split / "labels"
        if not label_dir.is_dir():
            continue
        for label_path in label_dir.glob("*.txt"):
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    class_id = int(parts[0])
                except ValueError:
                    continue
                if 0 <= class_id < class_count:
                    counts[class_id] += 1
    return counts


def catalog_match(name: str, catalog_by_name: dict[str, dict]) -> str:
    key = canonical(name)
    record = catalog_by_name.get(key)
    if record:
        return f"yes:{record.get('id', '')}"
    return "no"


def main() -> None:
    for required in (OBSEA_ROOT / "obsea_dataset.json", DEEPECOMAR_ROOT / "data.yaml", CATALOG_PATH):
        if not required.is_file():
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {required}")

    obsea_classes = json.loads((OBSEA_ROOT / "obsea_dataset.json").read_text(encoding="utf-8"))
    if not isinstance(obsea_classes, dict):
        raise ValueError("OBSEA JSON beklenen biçimde değil; sınıf adı -> kutu sayısı sözlüğü bekleniyor.")
    obsea_names = list(obsea_classes.keys())
    obsea_counts = {name: int(count) for name, count in obsea_classes.items()}

    deep_names = read_deepecomar_names(DEEPECOMAR_ROOT / "data.yaml")
    deep_counts = count_yolo_labels(DEEPECOMAR_ROOT, ("train", "valid", "test"), len(deep_names))

    catalog_data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    catalog_records = catalog_data.get("species", [])
    catalog_by_name = {
        canonical(item.get("scientific_name", "")): item
        for item in catalog_records
        if item.get("scientific_name")
    }

    obsea_base_names = {canonical(base_obsea_name(name)) for name in obsea_names}
    deep_canonical_names = {canonical(name) for name in deep_names}

    rows: list[dict[str, str | int]] = []

    for class_id, name in enumerate(obsea_names):
        base = base_obsea_name(name)
        key = canonical(base)
        if norm(name) in NON_FISH_LABELS:
            kind = "non_fish"
            recommendation = "Balık türü sınıflandırma/tespit sınıfına alma; ayrı tut veya hariç bırak."
        elif norm(name) in GENERIC_LABELS:
            kind = "generic_or_uncertain"
            recommendation = "Tür düzeyinde kesin değil; tür sınıfıyla birleştirme."
        elif key in deep_canonical_names:
            kind = "shared_taxon_candidate"
            recommendation = "Ortak tür adayı; varyant suffix'i metadata olarak koru, görüntüleri incele ve split'i kaynak/video bazlı yap."
        else:
            kind = "obsea_only_or_unmatched"
            recommendation = "OBSEA'da var; DEEPECOMAR ile otomatik birleştirme. Katalog eşleşmesini ayrıca incele."

        alias_note = "accepted_name_alias_reviewed" if norm(base) in ALIASES else ""
        rows.append({
            "source": "OBSEA",
            "class_id": class_id,
            "class_label_original": name,
            "base_label_candidate": base,
            "object_count": obsea_counts[name],
            "other_dataset_match": "yes" if key in deep_canonical_names else "no",
            "match_type": kind,
            "catalog_match": catalog_match(base, catalog_by_name),
            "taxonomy_note": alias_note,
            "recommendation": recommendation,
        })

    for class_id, name in enumerate(deep_names):
        key = canonical(name)
        if norm(name) in NON_FISH_LABELS:
            kind = "non_fish"
            recommendation = "Balık türü sınıflandırma sınıfına alma; tespit projesinde ayrı/ignore kategorisi olarak değerlendir."
        elif norm(name) in GENERIC_LABELS or norm(name).endswith(" sp-") or "prob" in norm(name) or "unid" in norm(name):
            kind = "generic_or_uncertain"
            recommendation = "Tür düzeyinde kesin değil; başka bir türle otomatik eşleştirme."
        elif key in obsea_base_names:
            kind = "shared_taxon_candidate"
            recommendation = "OBSEA ile ortak tür adayı; etiketi/metadata'yı incele ve kaynak/video bazlı split uygula."
        else:
            kind = "deepecomar_only_or_unmatched"
            recommendation = "DEEPECOMAR'da var; OBSEA ile otomatik birleştirme."

        alias_note = "accepted_name_alias_reviewed" if norm(name) in ALIASES else ""
        rows.append({
            "source": "DEEPECOMAR",
            "class_id": class_id,
            "class_label_original": name,
            "base_label_candidate": name,
            "object_count": deep_counts[class_id],
            "other_dataset_match": "yes" if key in obsea_base_names else "no",
            "match_type": kind,
            "catalog_match": catalog_match(name, catalog_by_name),
            "taxonomy_note": alias_note,
            "recommendation": recommendation,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "source", "class_id", "class_label_original", "base_label_candidate",
        "object_count", "other_dataset_match", "match_type", "catalog_match",
        "taxonomy_note", "recommendation",
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    shared_obsea = {
        canonical(base_obsea_name(name))
        for name in obsea_names
        if norm(name) not in NON_FISH_LABELS and norm(name) not in GENERIC_LABELS
    } & {
        canonical(name)
        for name in deep_names
        if norm(name) not in NON_FISH_LABELS and norm(name) not in GENERIC_LABELS
        and not norm(name).endswith(" sp-") and "prob" not in norm(name) and "unid" not in norm(name)
    }

    print("OBSEA sınıfı:", len(obsea_names))
    print("DEEPECOMAR sınıfı:", len(deep_names))
    print("OBSEA nesne kutusu (JSON):", sum(obsea_counts.values()))
    print("DEEPECOMAR nesne kutusu (train/valid/test etiketleri):", sum(deep_counts.values()))
    print("Ortak tür adı adayı (varyantlar temel ada indirgenerek):", len(shared_obsea))
    print("Ortak tür adayları:")
    for name in sorted(shared_obsea):
        print(" -", name)
    print("\nRapor:", OUTPUT_PATH)
    print("Not: Bu bir denetim raporudur; hiçbir görüntü, etiket veya model değiştirilmedi.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Collect a small, attributable pilot set of licensed fish photos from iNaturalist."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from PIL import Image
from io import BytesIO

API_URL = 'https://api.inaturalist.org/v1/observations'
USER_AGENT = "BalikPusula/0.1 (licensed fish image research collection)"
PLACE_ID_TURKIYE = 7183
ALLOWED_LICENSES = {"cc0", "cc-by"}
LICENSE_URLS = {
    "cc0": 'https://creativecommons.org/publicdomain/zero/1.0/',
    "cc-by": 'https://creativecommons.org/licenses/by/4.0/',
}
MANIFEST_FIELDS = [
    "catalog_id",
    "common_name_tr",
    "catalog_scientific_name",
    "inat_scientific_name",
    "inat_taxon_id",
    "observation_id",
    "photo_id",
    "photo_url",
    "observation_url",
    "photo_license",
    "license_url",
    "attribution",
    "observer_login",
    "observed_on",
    "width",
    "height",
    "relative_path",
    "sha256",
    "country_place_id",
]


def api_get(params: dict[str, object], retries: int = 4) -> dict:
    query = urlencode(params)
    request = Request(
        f"{API_URL}?{query}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt + 1 == retries:
                    raise
                time.sleep(3 * (attempt + 1))
                continue
            raise
        except (URLError, TimeoutError):
            if attempt + 1 == retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("iNaturalist API isteği tamamlanamadı.")


def image_url_candidates(photo: dict) -> list[str]:
    candidates: list[str] = []
    for key in ("large_url", "medium_url", "url"):
        value = str(photo.get(key, "")).strip()
        if not value:
            continue
        if "/square." in value:
            candidates.append(value.replace("/square.", "/large."))
        elif "/small." in value:
            candidates.append(value.replace("/small.", "/large."))
        candidates.append(value)
    return list(dict.fromkeys(candidates))


def image_extension(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return suffix
    return ".jpg"


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Türkiye'deki iNaturalist gözlemlerinden lisanslı balık fotoğrafları toplar."
    )
    parser.add_argument(
        "--catalog", type=Path, default=Path("catalog/species.json"),
        help="Tür kataloğunun JSON yolu (varsayılan: catalog/species.json)",
    )
    parser.add_argument(
        "--limit-per-species", type=int, default=5,
        help="İlk denemede tür başına indirilecek en fazla fotoğraf (varsayılan: 5)",
    )
    parser.add_argument(
        "--place-id", type=int, default=PLACE_ID_TURKIYE,
        help="iNaturalist ülke/yer kimliği (Türkiye: 7183)",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("dataset/raw/inaturalist_turkey"),
        help="İndirilen görsellerin klasörü",
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("catalog/image_sources.csv"),
        help="Lisans ve atıf bilgilerinin kaydedileceği CSV",
    )
    parser.add_argument(
        "--delay", type=float, default=1.1,
        help="Tür sorguları arasındaki bekleme süresi (saniye)",
    )
    args = parser.parse_args()

    if args.limit_per_species < 1:
        parser.error("--limit-per-species en az 1 olmalıdır.")
    if args.delay < 1.0:
        parser.error("iNaturalist API kullanımını sınırlamak için --delay en az 1.0 olmalıdır.")
    if not args.catalog.is_file():
        print(f"Katalog bulunamadı: {args.catalog}", file=sys.stderr)
        return 2

    with args.catalog.open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    species = catalog.get("species")
    if not isinstance(species, list):
        print("Katalogda 'species' listesi bulunamadı.", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, object]] = []
    if args.manifest.exists():
        with args.manifest.open(newline="", encoding="utf-8-sig") as handle:
            existing_rows = list(csv.DictReader(handle))
    existing_photo_ids = {str(row.get("photo_id", "")) for row in existing_rows}
    existing_hashes = {str(row.get("sha256", "")) for row in existing_rows}
    rows = list(existing_rows)

    total_downloaded = 0
    total_skipped_existing = 0
    species_with_results = 0
    errors = 0

    print(f"Katalogdaki tür sayısı: {len(species)}")
    print("Kaynak: iNaturalist | Yer: Türkiye | Lisans: CC0 ve CC BY")
    print(f"Tür başına deneme sınırı: {args.limit_per_species}")
    print("Bu ilk çalışma küçük bir pilot indirmedir; tam veri toplama değildir.\n")

    for index, entry in enumerate(species, start=1):
        scientific_name = str(entry.get("scientific_name", "")).strip()
        catalog_id = str(entry.get("id", "")).strip()
        common_name = str(entry.get("common_name_tr", "")).strip()
        if not scientific_name or not catalog_id:
            print(f"[{index}/{len(species)}] Eksik katalog alanı; kayıt atlandı.")
            continue

        params = {
            "taxon_name": scientific_name,
            "place_id": args.place_id,
            "quality_grade": "research",
            "photos": "true",
            "photo_license": "cc0,cc-by",
            "per_page": 200,
            "page": 1,
            "order_by": "observed_on",
            "order": "desc",
        }

        try:
            payload = api_get(params)
        except Exception as exc:  # continue so one API failure does not stop the catalog scan
            errors += 1
            print(f"[{index}/{len(species)}] {scientific_name}: API hatası ({exc})")
            time.sleep(args.delay)
            continue

        observations = payload.get("results", [])
        total_results = int(payload.get("total_results", 0) or 0)
        downloaded_for_species = 0
        matched_name = ""

        for observation in observations:
            taxon = observation.get("taxon") or {}
            inat_name = str(taxon.get("name", "")).strip()
            matched_name = matched_name or inat_name
            if inat_name.casefold() != scientific_name.casefold():
                continue

            observation_id = observation.get("id")
            observer_login = str((observation.get("user") or {}).get("login", ""))
            observed_on = str(observation.get("observed_on", ""))
            observation_url = f"https://www.inaturalist.org/observations/{observation_id}"

            for photo in observation.get("photos", []):
                if downloaded_for_species >= args.limit_per_species:
                    break
                photo_id = str(photo.get("id", ""))
                license_code = str(photo.get("license_code", "")).lower()
                photo_urls = image_url_candidates(photo)
                if not photo_id or not photo_urls or license_code not in ALLOWED_LICENSES:
                    continue
                if photo_id in existing_photo_ids:
                    total_skipped_existing += 1
                    continue

                image_bytes = None
                photo_url = ""
                image_format = "JPEG"
                width = height = 0
                for candidate_url in photo_urls:
                    try:
                        request = Request(candidate_url, headers={"User-Agent": USER_AGENT})
                        with urlopen(request, timeout=60) as response:
                            candidate_bytes = response.read()
                        with Image.open(BytesIO(candidate_bytes)) as image:
                            image.verify()
                        with Image.open(BytesIO(candidate_bytes)) as image:
                            candidate_width, candidate_height = image.size
                            candidate_format = image.format or "JPEG"
                        if candidate_width < 160 or candidate_height < 160:
                            continue
                        image_bytes = candidate_bytes
                        photo_url = candidate_url
                        width, height = candidate_width, candidate_height
                        image_format = candidate_format
                        break
                    except Exception:
                        continue
                if image_bytes is None:
                    continue

                digest = hashlib.sha256(image_bytes).hexdigest()
                if digest in existing_hashes:
                    total_skipped_existing += 1
                    existing_photo_ids.add(photo_id)
                    continue

                ext = image_extension(photo_url)
                if image_format.upper() == "PNG":
                    ext = ".png"
                elif image_format.upper() == "WEBP":
                    ext = ".webp"
                elif image_format.upper() in {"JPEG", "JPG"}:
                    ext = ".jpg"

                species_dir = args.out_dir / catalog_id
                species_dir.mkdir(parents=True, exist_ok=True)
                filename = f"obs_{observation_id}_photo_{photo_id}{ext}"
                image_path = species_dir / filename
                image_path.write_bytes(image_bytes)
                relative_path = image_path.as_posix()

                rows.append({
                    "catalog_id": catalog_id,
                    "common_name_tr": common_name,
                    "catalog_scientific_name": scientific_name,
                    "inat_scientific_name": inat_name,
                    "inat_taxon_id": taxon.get("id", ""),
                    "observation_id": observation_id,
                    "photo_id": photo_id,
                    "photo_url": photo_url,
                    "observation_url": f"https://www.inaturalist.org/observations/{observation_id}",
                    "photo_license": license_code,
                    "license_url": LICENSE_URLS[license_code],
                    "attribution": str(photo.get("attribution", "")),
                    "observer_login": observer_login,
                    "observed_on": observed_on,
                    "width": width,
                    "height": height,
                    "relative_path": relative_path,
                    "sha256": digest,
                    "country_place_id": args.place_id,
                })
                existing_photo_ids.add(photo_id)
                existing_hashes.add(digest)
                downloaded_for_species += 1
                total_downloaded += 1

            if downloaded_for_species >= args.limit_per_species:
                break

        if total_results > 0:
            species_with_results += 1
        status = f"indirilen={downloaded_for_species}, lisanslı gözlem={total_results}"
        if matched_name and matched_name.casefold() != scientific_name.casefold():
            status += f", iNat eşleşmesi farklı={matched_name} (otomatik indirme yapılmadı)"
        print(f"[{index}/{len(species)}] {common_name} | {scientific_name}: {status}")
        write_manifest(args.manifest, rows)
        time.sleep(args.delay)

    print("\nPİLOT İNDİRME TAMAMLANDI")
    print(f"İndirilen yeni fotoğraf: {total_downloaded}")
    print(f"Daha önce kayıtlı/tekrarlı atlanan: {total_skipped_existing}")
    print(f"En az bir araştırma sınıfı gözlemi bulunan tür: {species_with_results}")
    print(f"API hatası: {errors}")
    print(f"Görsel klasörü: {args.out_dir}")
    print(f"Lisans ve atıf manifesti: {args.manifest}")
    print("Not: İndirilen fotoğraflar henüz eğitim verisine eklenmedi; önce kalite ve taksonomi denetimi yapılmalıdır.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

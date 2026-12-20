#!/usr/bin/env python3
"""Collect attributable, openly licensed fish photos from distinct iNaturalist observations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from PIL import Image

API_URL = 'https://api.inaturalist.org/v1/observations'
USER_AGENT = "BalikPusula/0.2 (licensed fish image research collection)"
TURKIYE_PLACE_ID = 7183
ALLOWED_LICENSES = {"cc0", "cc-by"}
LICENSE_URLS = {
    "cc0": 'https://creativecommons.org/publicdomain/zero/1.0/',
    "cc-by": 'https://creativecommons.org/licenses/by/4.0/',
}
MANIFEST_FIELDS = [
    "catalog_id", "common_name_tr", "catalog_scientific_name", "inat_scientific_name",
    "inat_taxon_id", "observation_id", "photo_id", "photo_url", "observation_url",
    "photo_license", "license_url", "attribution", "observer_login", "observed_on",
    "width", "height", "relative_path", "sha256", "country_place_id",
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
            else:
                raise
        except (URLError, TimeoutError):
            if attempt + 1 == retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("iNaturalist API request failed after retries.")


def photo_urls(photo: dict) -> list[str]:
    urls: list[str] = []
    for key in ("large_url", "medium_url", "url"):
        value = str(photo.get(key, "")).strip()
        if not value:
            continue
        if "/square." in value:
            urls.append(value.replace("/square.", "/large."))
        elif "/small." in value:
            urls.append(value.replace("/small.", "/large."))
        urls.append(value)
    return list(dict.fromkeys(urls))


def extension_for(url: str, image_format: str) -> str:
    fmt = image_format.upper()
    if fmt == "PNG":
        return ".png"
    if fmt == "WEBP":
        return ".webp"
    if fmt in {"JPEG", "JPG"}:
        return ".jpg"
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"


def fetch_photo(photo: dict, min_edge: int) -> tuple[bytes, str, int, int, str] | None:
    candidates = photo_urls(photo)
    for url in candidates:
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=60) as response:
                data = response.read()
            with Image.open(BytesIO(data)) as image:
                image.verify()
            with Image.open(BytesIO(data)) as image:
                width, height = image.size
                image_format = image.format or "JPEG"
            if min(width, height) < min_edge:
                continue
            return data, url, width, height, image_format
        except Exception:
            continue
    return None


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_existing(path: Path) -> tuple[list[dict[str, str]], set[str], set[str], dict[str, set[str]]]:
    if not path.exists():
        return [], set(), set(), defaultdict(set)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    photo_ids = {row.get("photo_id", "") for row in rows if row.get("photo_id")}
    hashes = {row.get("sha256", "") for row in rows if row.get("sha256")}
    observations_by_species: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        species_id = row.get("catalog_id", "")
        observation_id = row.get("observation_id", "")
        if species_id and observation_id:
            observations_by_species[species_id].add(observation_id)
    return rows, photo_ids, hashes, observations_by_species


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect one licensed image from each distinct Turkey-based iNaturalist fish observation."
    )
    parser.add_argument("--catalog", type=Path, default=Path("catalog/species.json"))
    parser.add_argument("--target-observations-per-species", type=int, default=50)
    parser.add_argument("--place-id", type=int, default=TURKIYE_PLACE_ID)
    parser.add_argument("--out-dir", type=Path, default=Path("dataset/raw/inaturalist_turkey"))
    parser.add_argument("--manifest", type=Path, default=Path("catalog/image_sources.csv"))
    parser.add_argument("--delay", type=float, default=1.1)
    parser.add_argument("--min-photo-edge", type=int, default=240)
    parser.add_argument("--max-pages-per-species", type=int, default=10)
    args = parser.parse_args()

    if args.target_observations_per_species < 1:
        parser.error("--target-observations-per-species must be at least 1")
    if args.delay < 1.0:
        parser.error("--delay must be at least 1.0 seconds")
    if args.min_photo_edge < 1 or args.max_pages_per_species < 1:
        parser.error("Image edge and page limit must be positive")
    if not args.catalog.is_file():
        print(f"Catalog not found: {args.catalog}", file=sys.stderr)
        return 2

    with args.catalog.open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    species = catalog.get("species")
    if not isinstance(species, list):
        print("Catalog does not contain a 'species' list.", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, existing_photo_ids, existing_hashes, observations_by_species = load_existing(args.manifest)
    original_rows = len(rows)
    new_images = 0
    exact_taxon_observations = 0
    species_with_new_images = 0
    api_errors = 0
    image_errors = 0

    print(f"Catalog species: {len(species)}")
    print("Source: iNaturalist | Place: Turkey | Photo licenses: CC0 / CC BY")
    print(f"Target: up to {args.target_observations_per_species} DISTINCT observations per species")
    print(f"One selected photo per observation; minimum image short edge: {args.min_photo_edge}px")
    print("Existing manifest entries are retained; observations already represented are not downloaded again.\n")

    for index, entry in enumerate(species, start=1):
        scientific_name = str(entry.get("scientific_name", "")).strip()
        catalog_id = str(entry.get("id", "")).strip()
        common_name = str(entry.get("common_name_tr", "")).strip()
        if not scientific_name or not catalog_id:
            print(f"[{index}/{len(species)}] Missing catalog fields; skipped.")
            continue

        represented = observations_by_species[catalog_id]
        remaining = max(0, args.target_observations_per_species - len(represented))
        if remaining == 0:
            print(f"[{index}/{len(species)}] {common_name} | {scientific_name}: already has {len(represented)} distinct observations")
            continue

        added_for_species = 0
        exact_matches = 0
        page = 1
        pages_used = 0
        mismatched_names: set[str] = set()
        species_image_errors = 0
        total_results: int | None = None

        while added_for_species < remaining and pages_used < args.max_pages_per_species:
            params = {
                "taxon_name": scientific_name,
                "place_id": args.place_id,
                "quality_grade": "research",
                "photos": "true",
                "photo_license": "cc0,cc-by",
                "per_page": 200,
                "page": page,
                "order_by": "observed_on",
                "order": "desc",
            }
            try:
                payload = api_get(params)
            except Exception as exc:
                api_errors += 1
                print(f"[{index}/{len(species)}] {scientific_name}: API error on page {page}: {exc}")
                break

            observations = payload.get("results", [])
            total_results = int(payload.get("total_results", 0) or 0)
            pages_used += 1
            if not observations:
                break

            for observation in observations:
                taxon = observation.get("taxon") or {}
                inat_name = str(taxon.get("name", "")).strip()
                if inat_name.casefold() != scientific_name.casefold():
                    if inat_name:
                        mismatched_names.add(inat_name)
                    continue
                exact_matches += 1
                observation_id = str(observation.get("id", ""))
                if not observation_id or observation_id in represented:
                    continue

                eligible_photos = []
                for photo in observation.get("photos", []):
                    license_code = str(photo.get("license_code", "")).lower()
                    photo_id = str(photo.get("id", ""))
                    urls = photo_urls(photo)
                    if not photo_id or photo_id in existing_photo_ids or not urls:
                        continue
                    if license_code not in ALLOWED_LICENSES:
                        continue
                    width = int(photo.get("width") or 0)
                    height = int(photo.get("height") or 0)
                    eligible_photos.append((width * height, photo))

                # Prefer the highest-resolution photo, and use only one photo per observation.
                eligible_photos.sort(key=lambda item: item[0], reverse=True)
                saved = False
                for _, photo in eligible_photos:
                    downloaded = fetch_photo(photo, args.min_photo_edge)
                    if downloaded is None:
                        species_image_errors += 1
                        image_errors += 1
                        continue
                    image_bytes, photo_url, width, height, image_format = downloaded
                    digest = hashlib.sha256(image_bytes).hexdigest()
                    if digest in existing_hashes:
                        existing_photo_ids.add(str(photo.get("id", "")))
                        continue

                    photo_id = str(photo.get("id"))
                    license_code = str(photo.get("license_code", "")).lower()
                    suffix = extension_for(photo_url, image_format)
                    species_dir = args.out_dir / catalog_id
                    species_dir.mkdir(parents=True, exist_ok=True)
                    image_path = species_dir / f"obs_{observation_id}_photo_{photo_id}{suffix}"
                    image_path.write_bytes(image_bytes)

                    user = observation.get("user") or {}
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
                        "observer_login": str(user.get("login", "")),
                        "observed_on": str(observation.get("observed_on", "")),
                        "width": width,
                        "height": height,
                        "relative_path": image_path.as_posix(),
                        "sha256": digest,
                        "country_place_id": args.place_id,
                    })
                    existing_photo_ids.add(photo_id)
                    existing_hashes.add(digest)
                    represented.add(observation_id)
                    saved = True
                    added_for_species += 1
                    new_images += 1
                    break

                if added_for_species >= remaining:
                    break

            write_manifest(args.manifest, rows)
            if added_for_species >= remaining:
                break
            if total_results is not None and page * 200 >= total_results:
                break
            page += 1
            time.sleep(args.delay)

        if exact_matches:
            exact_taxon_observations += exact_matches
        if added_for_species:
            species_with_new_images += 1
        print(
            f"[{index}/{len(species)}] {common_name} | {scientific_name}: "
            f"new_images={added_for_species}, distinct_observations_total={len(represented)}, "
            f"exact_taxon_observations_seen={exact_matches}, image_errors={species_image_errors}"
        )
        if mismatched_names:
            print("    Excluded taxon-name mismatches:", "; ".join(sorted(mismatched_names)))
        write_manifest(args.manifest, rows)
        time.sleep(args.delay)

    newly_added_observations = new_images
    print("\nCOLLECTION COMPLETE")
    print(f"New photos downloaded: {new_images}")
    print(f"New distinct observations added: {newly_added_observations}")
    print(f"Manifest rows before: {original_rows}")
    print(f"Manifest rows now: {len(rows)}")
    print(f"Species with new images: {species_with_new_images}")
    print(f"Exact-name observations examined: {exact_taxon_observations}")
    print(f"API errors: {api_errors}")
    print(f"Photo download/validation failures: {image_errors}")
    print(f"Image directory: {args.out_dir}")
    print(f"Attribution manifest: {args.manifest}")
    print("Note: All retained rows require image-level quality review before model training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

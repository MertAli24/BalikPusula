from pathlib import Path
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DETECTOR_PATH = (
    ROOT / "models/external/fishial/detector_v26_n3/model.pt"
)

FISHIAL = ROOT / "models/external/fishial/beitv2_v0.10"
LOCAL_GALLERY_PATH = ROOT / "models/balikpusula_local_reference_v2.npz"
CATALOG_PATH = ROOT / "catalog/inaturalist_taxon_map.csv"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Bu türler bağımsız ön testimizde nispeten iyi sonuç verdi.
# Bunlar kesin teşhis garantisi değildir.
PILOT_SPECIES = {
    "Boops boops",
    "Diplodus puntazzo",
    "Diplodus sargus",
    "Diplodus vulgaris",
    "Lithognathus mormyrus",
}

IMAGE_SIZE = 640
DETECTION_CONFIDENCE = 0.15
DETECTION_IOU = 0.45
CROP_PADDING = 0.10

CONFIG = {
    "log_level": "WARNING",
    "dataset": {"path": str(FISHIAL / "database.pt")},
    "model": {
        "checkpoint_path": str(FISHIAL / "model.ckpt"),
        "backbone_model_name":
            "beitv2_base_patch16_224.in1k_ft_in22k_in1k",
        "embedding_dim": 512,
        "num_classes": 775,
        "arcface_s": 64.0,
        "arcface_m": 0.2,
        "pooling_type": "attention",
        "input_size": 224,
        "device": DEVICE,
    },
    "use_knn": True,
    "use_albumentations": False,
    "topk_centroid": 5,
    "topk_neighbors": 10,
    "topk_arcface": 30,
    "arcface_min_score": 0.1,
    "centroid_fallback_score": 0.1,
    "centroid_threshold": 0.7,
    "neighbor_threshold": 0.8,
}


def choose_photo():
    result = os.system(
        'osascript -e \'POSIX path of '
        '(choose file with prompt "BalıkPusula - Balık fotoğrafı seç")\' '
        '> /tmp/balikpusula_selected_photo.txt'
    )

    if result != 0:
        print("Fotoğraf seçimi iptal edildi.")
        return None

    path = Path(
        Path("/tmp/balikpusula_selected_photo.txt")
        .read_text()
        .strip()
    )

    return path




def species_key(name):
    return " ".join(str(name or "").strip().split()).casefold()


def load_catalog():
    catalog = {}

    # Ana Türkiye tür kataloğu
    with CATALOG_PATH.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            common = row.get("common_name_tr", "").strip()
            canonical = row.get("catalog_scientific_name", "").strip()
            alternate = row.get("inat_scientific_name", "").strip()

            for name in (canonical, alternate):
                if name:
                    catalog[species_key(name)] = {
                        "common": common,
                        "scientific": canonical or name,
                        "inat_name": alternate,
                    }

    # Ana tür kataloğundan eksik isimleri tamamla.
    species_path = ROOT / "catalog/species.json"
    if species_path.exists():
        data = json.loads(species_path.read_text(encoding="utf-8"))
        for item in data.get("species", []):
            scientific = item.get("scientific_name", "").strip()
            common = item.get("common_name_tr", "").strip()
            if scientific and common:
                catalog[species_key(scientific)] = {
                    "common": common,
                    "scientific": scientific,
                    "inat_name": scientific,
                }

    # Fishial'da bulunan ek türlerin Türkçe adları.
    extra_path = ROOT / "catalog/fishial_turkish_names.json"
    if extra_path.exists():
        extras = json.loads(extra_path.read_text(encoding="utf-8"))
        for scientific, common in extras.items():
            catalog[species_key(scientific)] = {
                "common": common,
                "scientific": scientific,
                "inat_name": scientific,
            }

    return catalog


def detect_fish(detector, rgb):
    height, width = rgb.shape[:2]

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    result = detector.predict(
        source=bgr,
        imgsz=IMAGE_SIZE,
        conf=DETECTION_CONFIDENCE,
        iou=DETECTION_IOU,
        device=DEVICE,
        verbose=False,
        save=False,
    )[0]

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return rgb, {
            "detected": False,
            "count": 0,
            "confidence": None,
        }

    confidences = boxes.conf.detach().cpu().numpy()
    best_index = int(np.argmax(confidences))

    confidence = float(confidences[best_index])

    x1, y1, x2, y2 = map(
        int,
        boxes.xyxy[best_index].detach().cpu().tolist()
    )

    pad_x = int((x2 - x1) * CROP_PADDING)
    pad_y = int((y2 - y1) * CROP_PADDING)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    crop = rgb[y1:y2, x1:x2].copy()

    if crop.size == 0:
        raise ValueError("YOLO geçerli bir balık kırpımı oluşturamadı.")

    return crop, {
        "detected": True,
        "count": len(boxes),
        "confidence": confidence,
        "bbox": (x1, y1, x2, y2),
    }




def get_local_candidate(classifier, rgb, catalog):
    if not LOCAL_GALLERY_PATH.is_file():
        return None

    try:
        gallery = np.load(LOCAL_GALLERY_PATH, allow_pickle=False)

        clean = classifier._preprocess_image(rgb, img_index=0)
        tensor = classifier.transform(
            Image.fromarray(clean)
        ).unsqueeze(0).to(classifier.device)

        classifier.model.eval()
        with torch.inference_mode():
            embedding, _, _ = classifier.model(
                tensor,
                return_softmax=False,
                return_attention_map=False,
            )

        query = embedding.float().cpu().numpy().reshape(-1)
        query /= max(float(np.linalg.norm(query)), 1e-12)

        references = gallery["embeddings"].astype(np.float32)
        similarities = references @ query
        best_index = int(np.argmax(similarities))

        scientific = str(gallery["scientific_names"][best_index])
        info = catalog.get(species_key(scientific))

        return {
            "scientific": scientific,
            "common": info["common"] if info else "",
            "catalogued": info is not None,
            "similarity": float(similarities[best_index]),
        }

    except Exception as exc:
        print("Yerel galeri kullanılamadı:", str(exc))
        return None


def display_results(predictions, catalog, detection, local_candidate=None, display_names=None):
    print("\n" + "=" * 62)
    print("                 BALIKPUSULA")
    print("              BALIK TANIMA")
    print("=" * 62)

    if detection["detected"]:
        print("Balık tespit edildi.")
        print("Tespit kutusu sayısı:", detection["count"])
        print("Tespit skoru:", f'{detection["confidence"]:.3f}')
    else:
        print("UYARI: Dedektör balık bulamadı.")
        print("Orijinal fotoğraf sınıflandırıldı.")

    candidates = []
    seen = set()

    for prediction in predictions:
        scientific = prediction.name
        key = scientific.casefold()

        if key in seen:
            continue

        seen.add(key)
        info = catalog.get(species_key(scientific))

        candidates.append({
            "scientific": scientific,
            "common": (
                info.get("common") if info and info.get("common")
                else (display_names or {}).get(species_key(scientific), "")
            ),
            "score": float(prediction.accuracy),
            "catalogued": info is not None,
        })

        if len(candidates) >= 30:
            break

    if not candidates:
        print("Model geçerli bir tahmin üretemedi.")
        return

    best = candidates[0]

    use_local = (
        not best["catalogued"]
        and local_candidate is not None
        and local_candidate["catalogued"]
        and local_candidate["similarity"] >= 0.79
    )

    print("\n" + "=" * 62)
    print("                  SİSTEM SONUCU")
    print("=" * 62)

    if use_local:
        print("Kaynak: Fishial + yerel referans galerisi")
        print("Türkçe adı:", local_candidate["common"])
        print("Bilimsel adı:", local_candidate["scientific"])
        print("Galeri benzerliği:", f'{local_candidate["similarity"]:.4f}')
        print("\nFishial ilk tahmini:", best["scientific"])
    else:
        print("Kaynak: Fishial sınıflandırıcısı")
        print("Türkçe adı:", best["common"] or "Türkçe ad bulunamadı")
        if best["common"] and not best["catalogued"]:
            print("Ad notu: Görüntüleme sözlüğü karşılığıdır; "
                  "Türkiye'de yerleşik ad olduğu doğrulanmamış olabilir.")
        print("Bilimsel adı:", best["scientific"])
        print("Ham model skoru:", f'{best["score"]:.4f}')

    if use_local:
        print("\nYerel galeri adayı:", local_candidate["common"] or local_candidate["scientific"])
        print("Galeri bilimsel adı:", local_candidate["scientific"])
        print("Benzerlik:", f'{local_candidate["similarity"]:.4f}')

    print("\nFISHIAL İLK 5 ADAYI")
    print("-" * 62)

    for rank, candidate in enumerate(candidates[:8], 1):
        print(f'{rank}. {candidate["common"] or "Türkçe ad eşleşmedi"}')
        print("   Bilimsel ad:", candidate["scientific"])
        print("   Ham skor:", f'{candidate["score"]:.4f}')

    if not best["catalogued"]:
        alternatives = [c for c in candidates if c["catalogued"]]
        if alternatives:
            alt = alternatives[0]
            print("\nTÜRKİYE KATALOĞUNDAKİ EN YAKIN ALTERNATİF")
            print(alt["common"])
            print(alt["scientific"])
            print("Ham skor:", f'{alt["score"]:.4f}')

    print("\nBilgi: Model skoru ve galeri benzerliği doğrulanmış")
    print("olasılık yüzdesi değildir. Sonuç kesin teşhis değildir.")
    print("=" * 62)



def main():
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1]).expanduser()
    else:
        image_path = choose_photo()

    if image_path is None:
        return

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Fotoğraf bulunamadı: {image_path}"
        )

    for path in (DETECTOR_PATH, FISHIAL / "model.ckpt",
                 FISHIAL / "database.pt", CATALOG_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Gerekli dosya bulunamadı: {path}"
            )

    print("\nBalıkPusula başlatılıyor...")
    print("Cihaz:", DEVICE)
    print("Fotoğraf:", image_path.name)

    with Image.open(image_path) as im:
        rgb = np.asarray(
            ImageOps.exif_transpose(im).convert("RGB")
        ).copy()

    if min(rgb.shape[:2]) < 32:
        raise ValueError("Fotoğraf çözünürlüğü çok düşük.")

    print("Görüntü boyutu:", rgb.shape[1], "x", rgb.shape[0])

    catalog = load_catalog()

    display_names_path = ROOT / "catalog/fishial_turkish_names_775_proposed.json"
    with display_names_path.open(encoding="utf-8") as f:
        raw_display_names = json.load(f)

    display_names = {
        species_key(scientific): common
        for scientific, common in raw_display_names.items()
    }

    print("Türkiye hedef kataloğu: 77 tür")
    print("Türkçe görüntüleme sözlüğü:", len(display_names), "tür")

    print("Türkiye hedef kataloğu: 77 tür + ek Fishial isimleri")
    print("\nYOLO dedektörü yükleniyor...")

    detector = YOLO(str(DETECTOR_PATH))

    classification_image, detection = detect_fish(
        detector, rgb
    )

    print("\nFishial sınıflandırıcısı yükleniyor...")

    sys.path.insert(0, str(FISHIAL))
    from inference import EmbeddingClassifier

    try:
        from numpy._core import multiarray
    except ImportError:
        from numpy.core import multiarray

    safe_types = [
        np.ndarray,
        np.dtype,
        multiarray._reconstruct,
        multiarray.scalar,
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]

    classifier = None

    try:
        with torch.serialization.safe_globals(safe_types):
            classifier = EmbeddingClassifier(CONFIG)

        predictions_batch = classifier([classification_image])
        predictions = predictions_batch[0]

        local_candidate = get_local_candidate(
            classifier, classification_image, catalog
        )

        display_results(predictions, catalog, detection, local_candidate, display_names)

    finally:
        if classifier is not None:
            classifier.cleanup()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nİşlem kullanıcı tarafından durduruldu.")
    except Exception as exc:
        print("\nBALIKPUSULA HATASI:")
        print(type(exc).__name__, str(exc))
        raise

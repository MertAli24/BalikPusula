from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/balikpusula_mobilenetv2.keras"
CLASS_PATH = ROOT / "models/class_names.json"
MANIFEST = ROOT / "outputs/data_split.csv"

IMG_SIZE = (160, 160)


def predict_image(image_path):
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Egitilmis model bulunamadi.")

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Fotograf bulunamadi: {image_path}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    classes = json.loads(
        CLASS_PATH.read_text(encoding="utf-8")
    )

    image_data = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image_data,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    image = tf.expand_dims(image, axis=0)

    probabilities = model.predict(image, verbose=0)[0]

    top_indices = np.argsort(probabilities)[::-1][:3]

    print("\n" + "=" * 50)
    print("BALIKPUSULA - BALIK TANIMA SONUCU")
    print("=" * 50)

    print("Fotoğraf:", image_path.name)

    for rank, index in enumerate(top_indices, start=1):
        print(
            f"{rank}. {classes[index]}: "
            f"%{probabilities[index] * 100:.2f}"
        )

    best_index = top_indices[0]

    print("\nEN YUKSEK TAHMIN:")
    print(classes[best_index])

    print("\nNOT:")
    print("Model yalnizca egitimdeki 9 sinifi tanir.")
    print("Tahmin skoru kesin dogruluk garantisi degildir.")
    print("=" * 50)


def main():
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1]).expanduser()
    else:
        # Komutla fotoğraf verilmezse test kümesinden
        # ilk fotoğraf otomatik seçilir.
        df = pd.read_csv(MANIFEST)
        test_sample = df[df["split"] == "test"].iloc[0]

        image_path = Path(test_sample["filepath"])

        print("Otomatik test fotoğrafı seçildi.")
        print("Gerçek sınıf:", test_sample["class"])

    predict_image(image_path)


if __name__ == "__main__":
    main()

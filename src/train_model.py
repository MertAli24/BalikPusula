from pathlib import Path
import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. AYARLAR
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "outputs/data_split.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "balikpusula_mobilenetv2.keras"

IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# --------------------------------------------------
# 2. VERI SETINI OKU
# --------------------------------------------------

print("=" * 60)
print("BALIKPUSULA - CNN MODEL EGITIMI")
print("=" * 60)

if not MANIFEST.exists():
    raise FileNotFoundError("data_split.csv bulunamadi.")

df = pd.read_csv(MANIFEST)

required_columns = {"filepath", "class", "split", "group_id"}

if not required_columns.issubset(df.columns):
    raise ValueError("Veri manifest dosyasinda eksik sutun var.")

if not df["filepath"].map(lambda p: Path(p).is_file()).all():    raise FileNotFoundError("Bazi fotoğraf dosyalari bulunamadi.")

classes = sorted(df["class"].unique())

class_to_index = {
    name: index for index, name in enumerate(classes)
}

df["label"] = df["class"].map(class_to_index)

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

print("\nSINIFLAR:")
for index, name in enumerate(classes):
    print(f"{index}: {name}")

print("\nVERI DAGILIMI:")
print("Egitim:", len(train_df))
print("Dogrulama:", len(val_df))
print("Test:", len(test_df))

# --------------------------------------------------
# 3. GORUNTU OKUMA
# --------------------------------------------------

def load_image(filepath, label):
    image_data = tf.io.read_file(filepath)

    image = tf.io.decode_image(
        image_data,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    return image, label


def create_dataset(dataframe, training=False):
    paths = dataframe["filepath"].astype(str).values
    labels = dataframe["label"].astype("int32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

# --------------------------------------------------
# 4. SINIF AGIRLIKLARI
# --------------------------------------------------

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(classes)),
    y=train_df["label"].values
)

class_weights = {
    index: float(weight)
    for index, weight in enumerate(weights)
}

print("\nSINIF AGIRLIKLARI:")
for name, weight in zip(classes, weights):
    print(f"{name}: {weight:.3f}")

# --------------------------------------------------
# 5. MOBILENETV2 TABANLI CNN
# --------------------------------------------------

print("\nMobileNetV2 yukleniyor...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Once mevcut convolution katmanlarini donduruyoruz.
base_model.trainable = False

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
], name="data_augmentation")

inputs = tf.keras.Input(
    shape=(*IMG_SIZE, 3),
    name="fish_image"
)

x = augmentation(inputs)

# MobileNetV2 icin [0,255] -> [-1,1]
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.25)(x)

outputs = tf.keras.layers.Dense(
    len(classes),
    activation="softmax",
    name="fish_classification"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="BalikPusula_MobileNetV2"
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nMODEL MIMARISI:")
model.summary()

# --------------------------------------------------
# 6. EGITIM
# --------------------------------------------------

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=0.000001
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True
    )
]

print("\nEGITIM BASLIYOR...")
print("Cihazlar:", tf.config.list_physical_devices())

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# En iyi kaydedilen modeli kullan.
if not MODEL_PATH.exists():
    raise RuntimeError("Model dosyasi olusturulamadi.")

model = tf.keras.models.load_model(MODEL_PATH)

# --------------------------------------------------
# 7. TEST
# --------------------------------------------------

print("\nTEST DEGERLENDIRMESI")

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

y_prob = model.predict(test_ds, verbose=1)

y_pred = np.argmax(y_prob, axis=1)

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(classes))
)

# --------------------------------------------------
# 8. SONUCLARI KAYDET
# --------------------------------------------------

(ROOT / "models/class_names.json").write_text(
    json.dumps(classes, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

(ROOT / "outputs/classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

pd.DataFrame(history.history).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

metrics = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "train_images": len(train_df),
    "validation_images": len(val_df),
    "test_images": len(test_df),
    "classes": classes
}

(OUTPUT_DIR / "test_metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

# Egitim grafikleri
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"], label="Egitim")
axes[0].plot(history.history["val_accuracy"], label="Dogrulama")
axes[0].set_title("Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Egitim")
axes[1].plot(history.history["val_loss"], label="Dogrulama")
axes[1].set_title("Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "training_history.png",
    dpi=150
)
plt.close()

# Confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(12, 10))

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("BalikPusula - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150
)

plt.close()

# --------------------------------------------------
# 9. SONUC
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL EGITIMI TAMAMLANDI")
print("=" * 60)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

print("\nSINIFLANDIRMA RAPORU:")
print(report)

print("\nOLUSTURULAN DOSYALAR:")
print("Model:", MODEL_PATH)
print("Siniflar: models/class_names.json")
print("Egitim grafigi: outputs/training_history.png")
print("Confusion matrix: outputs/confusion_matrix.png")
print("Test metrikleri: outputs/test_metrics.json")

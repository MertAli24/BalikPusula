from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FISH_ROOT = ROOT / "dataset/raw/source/Fish_Dataset/Fish_Dataset"
OUTPUT = ROOT / "outputs/dataset_samples.png"

classes = sorted(
    p for p in FISH_ROOT.iterdir() if p.is_dir()
)

fig, axes = plt.subplots(
    len(classes), 2,
    figsize=(10, 3 * len(classes)),
    squeeze=False
)

for index, class_folder in enumerate(classes):

    normal_folders = [
        p for p in class_folder.iterdir()
        if p.is_dir() and "gt" not in p.name.lower()
    ]

    mask_folders = [
        p for p in class_folder.iterdir()
        if p.is_dir() and "gt" in p.name.lower()
    ]

    extensions = {".png", ".jpg", ".jpeg"}

    fish_images = sorted(
        p for folder in normal_folders
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    mask_images = sorted(
        p for folder in mask_folders
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    if not fish_images or not mask_images:
        continue

    fish_path = fish_images[0]

    mask_lookup = {
        p.name: p for p in mask_images
    }

    mask_path = mask_lookup.get(fish_path.name)

    if mask_path is None:
        print("Maske bulunamadi:", class_folder.name)
        continue

    fish = Image.open(fish_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    axes[index, 0].imshow(fish)
    axes[index, 0].set_title(
        f"{class_folder.name} - Balik"
    )

    axes[index, 1].imshow(mask, cmap="gray")
    axes[index, 1].set_title("Ground Truth Maskesi")

    for ax in axes[index]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT, dpi=120, bbox_inches="tight")

print("Gorsel inceleme tamamlandi!")
print("Dosya:", OUTPUT)

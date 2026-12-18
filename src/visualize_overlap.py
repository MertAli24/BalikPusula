from pathlib import Path
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import re

ROOT = Path(__file__).resolve().parents[1]

NA_ROOT = ROOT / "dataset/raw/source/NA_Fish_Dataset"
FISH_ROOT = ROOT / "dataset/raw/source/Fish_Dataset/Fish_Dataset"

CSV = ROOT / "outputs/dataset_overlap_audit.csv"
OUTPUT = ROOT / "outputs/overlap_visual_check.png"

def normalize(name):
    name = name.lower().replace("hourse", "horse")
    return re.sub(r"[^a-z0-9]", "", name)

df = pd.read_csv(CSV)

classes = sorted(df["class"].unique())

fig, axes = plt.subplots(
    len(classes), 4,
    figsize=(15, 3 * len(classes))
)

if len(classes) == 1:
    axes = [axes]

for row, class_name in enumerate(classes):

    candidates = df[df["class"] == class_name]
    candidates = candidates.sort_values("phash_distance").head(2)

    fish_class = next(
        p for p in FISH_ROOT.iterdir()
        if p.is_dir() and normalize(p.name) == normalize(class_name)
    )

    na_class = next(
        p for p in NA_ROOT.iterdir()
        if p.is_dir() and normalize(p.name) == normalize(class_name)
    )

    normal_folder = next(
        p for p in fish_class.iterdir()
        if p.is_dir() and "gt" not in p.name.lower()
    )

    fish_images = {
        p.name: p for p in normal_folder.rglob("*")
        if p.is_file()
    }

    for pair_index, (_, item) in enumerate(candidates.iterrows()):

        col = pair_index * 2

        na_path = na_class / item["na_image"]
        fish_path = fish_images.get(item["closest_fish_image"])

        for path, column, label in [
            (na_path, col, "NA"),
            (fish_path, col + 1, "Fish Dataset")
        ]:

            ax = axes[row][column]

            if path is not None and path.exists():
                with Image.open(path) as img:
                    ax.imshow(img.convert("RGB"))

                ax.set_title(label + "\n" + path.name, fontsize=8)
            else:
                ax.set_title("Goruntu bulunamadi")

            ax.axis("off")

        distance = item["phash_distance"]

        axes[row][col].set_ylabel(
            f"{class_name}\nUzaklik: {distance}",
            fontsize=9
        )

        axes[row][col + 1].set_ylabel("")

plt.tight_layout()
plt.savefig(OUTPUT, dpi=130, bbox_inches="tight")

print("Karsilastirma gorseli hazir!")
print(OUTPUT)

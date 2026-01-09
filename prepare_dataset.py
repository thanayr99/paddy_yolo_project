import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# Input dataset
BASE_DIR = Path("data/NitrogenDeficiencyImage")   # your original folder
TRAIN_DIR = BASE_DIR / "Training"
TEST_DIR = BASE_DIR / "Test"

# Output dataset
OUT_DIR = Path("data/paddy_classify")

def prepare_dataset():
    # Remove old prepared dataset if exists
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Classes = subfolders inside Training (e.g., Healthy, Deficient)
    classes = [d.name for d in TRAIN_DIR.iterdir() if d.is_dir()]
    print(f"✅ Found classes: {classes}")

    for cls in classes:
        # Get all images from Training/<class>
        class_dir = TRAIN_DIR / cls
        images = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"]:
            images.extend(class_dir.rglob(ext))

        # Train/val split (80/20)
        train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)

        # Create folders
        for split, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
            split_dir = OUT_DIR / split / cls
            split_dir.mkdir(parents=True, exist_ok=True)
            for img in split_imgs:
                shutil.copy(img, split_dir / img.name)

        # Copy test images (if available) into test/<class>
        test_class_dir = TEST_DIR / cls
        if test_class_dir.exists():
            test_imgs = []
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"]:
                test_imgs.extend(test_class_dir.rglob(ext))
            test_out_dir = OUT_DIR / "test" / cls
            test_out_dir.mkdir(parents=True, exist_ok=True)
            for img in test_imgs:
                shutil.copy(img, test_out_dir / img.name)

    print(f"✅ Dataset prepared at: {OUT_DIR}")

if __name__ == "__main__":
    prepare_dataset()

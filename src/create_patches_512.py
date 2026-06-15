from pathlib import Path

import cv2
import pandas as pd
import numpy as np


# ============================================================
# Configuration
# ============================================================

PATCH_SIZE = 512
STRIDE = 512

TRAIN_CSV = Path("data/splits/train.csv")
VAL_CSV = Path("data/splits/val.csv")

PATCHES_DIR = Path("data/patches_512")
PATCH_IMAGES_DIR = PATCHES_DIR / "images"
PATCH_MASKS_DIR = PATCHES_DIR / "masks"

SPLITS_DIR = Path("data/splits")

PATCH_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
PATCH_MASKS_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# Minimum percentage of road pixels required to keep a patch.
# 0.001 = 0.1% of pixels as road.
MIN_ROAD_RATIO = 0.001

# Keep some empty/background patches too.
# This helps the model learn background, but avoids too many empty examples.
KEEP_EMPTY_PATCHES = True
MAX_EMPTY_PATCHES_PER_IMAGE = 1


# ============================================================
# Helper functions
# ============================================================

def read_image_and_mask(image_path, mask_path):
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    return image, mask


def pad_to_patch_size(image, mask, patch_size):
    """
    Pads image and mask so that width and height are multiples of patch_size.
    """

    height, width = mask.shape

    new_height = int(np.ceil(height / patch_size) * patch_size)
    new_width = int(np.ceil(width / patch_size) * patch_size)

    pad_bottom = new_height - height
    pad_right = new_width - width

    image_padded = cv2.copyMakeBorder(
        image,
        top=0,
        bottom=pad_bottom,
        left=0,
        right=pad_right,
        borderType=cv2.BORDER_REFLECT
    )

    mask_padded = cv2.copyMakeBorder(
        mask,
        top=0,
        bottom=pad_bottom,
        left=0,
        right=pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )

    return image_padded, mask_padded


def create_patches_from_split(input_csv, split_name):
    df = pd.read_csv(input_csv)

    patch_records = []

    print(f"\nCreating patches for split: {split_name}")
    print(f"Original samples: {len(df)}")

    for sample_index, row in df.iterrows():
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image, mask = read_image_and_mask(image_path, mask_path)
        image, mask = pad_to_patch_size(image, mask, PATCH_SIZE)

        height, width = mask.shape

        empty_patches_kept = 0
        patch_id = 0

        for y in range(0, height - PATCH_SIZE + 1, STRIDE):
            for x in range(0, width - PATCH_SIZE + 1, STRIDE):
                image_patch = image[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
                mask_patch = mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

                binary_mask_patch = mask_patch > 128
                road_ratio = np.mean(binary_mask_patch)

                keep_patch = False

                if road_ratio >= MIN_ROAD_RATIO:
                    keep_patch = True
                elif KEEP_EMPTY_PATCHES and empty_patches_kept < MAX_EMPTY_PATCHES_PER_IMAGE:
                    keep_patch = True
                    empty_patches_kept += 1

                if not keep_patch:
                    patch_id += 1
                    continue

                base_name = image_path.stem.replace("_sat", "")

                patch_image_name = f"{split_name}_{base_name}_patch_{patch_id}_sat.jpg"
                patch_mask_name = f"{split_name}_{base_name}_patch_{patch_id}_mask.png"

                patch_image_path = PATCH_IMAGES_DIR / patch_image_name
                patch_mask_path = PATCH_MASKS_DIR / patch_mask_name

                cv2.imwrite(str(patch_image_path), image_patch)
                cv2.imwrite(str(patch_mask_path), mask_patch)

                patch_records.append({
                    "image_path": str(patch_image_path),
                    "mask_path": str(patch_mask_path),
                    "source_image_path": str(image_path),
                    "source_mask_path": str(mask_path),
                    "x": x,
                    "y": y,
                    "road_ratio": float(road_ratio),
                })

                patch_id += 1

        if (sample_index + 1) % 100 == 0:
            print(f"Processed {sample_index + 1} original images...")

    patch_df = pd.DataFrame(patch_records)

    output_csv = SPLITS_DIR / f"{split_name}_patches_512.csv"
    patch_df.to_csv(output_csv, index=False)

    print(f"\nFinished split: {split_name}")
    print(f"Patches created: {len(patch_df)}")
    print(f"CSV saved at: {output_csv}")

    return patch_df


# ============================================================
# Main
# ============================================================

def main():
    train_patches = create_patches_from_split(TRAIN_CSV, "train")
    val_patches = create_patches_from_split(VAL_CSV, "val")

    print("\nPatch creation finished successfully!")
    print(f"Train patches: {len(train_patches)}")
    print(f"Validation patches: {len(val_patches)}")


if __name__ == "__main__":
    main()

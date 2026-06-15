from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import random

# Reproducibility seed
SEED = 42
random.seed(SEED)

# CSV paths
TRAIN_CSV = Path("data/splits/train.csv")
VAL_CSV = Path("data/splits/val.csv")

# Load split files
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")

def show_sample(df, title):
    # Pick one random sample
    sample = df.sample(1, random_state=random.randint(0, 10000)).iloc[0]

    image_path = sample["image_path"]
    mask_path = sample["mask_path"]

    print(f"\n{title}")
    print(f"Image: {image_path}")
    print(f"Mask: {mask_path}")

    # Read image and mask
    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Binarize mask
    binary_mask = mask > 128

    # Create overlay
    overlay = image_rgb.copy()
    overlay[binary_mask] = [255, 0, 0]

    blended = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)

    # Plot sample
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title(f"{title} - Satellite Image")
    plt.imshow(image_rgb)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title(f"{title} - Road Mask")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title(f"{title} - Overlay")
    plt.imshow(blended)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# Show one training sample
show_sample(train_df, "Training Sample")

# Show one validation sample
show_sample(val_df, "Validation Sample")
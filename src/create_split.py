from pathlib import Path
import random
import pandas as pd

# Reproducibility seed
SEED = 42
random.seed(SEED)

# Dataset paths
RAW_DATA_DIR = Path("data/raw")
SPLITS_DIR = Path("data/splits")

# Create splits directory if it does not exist
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# Find all satellite images
satellite_images = sorted(RAW_DATA_DIR.rglob("*_sat.jpg"))

pairs = []

for image_path in satellite_images:
    mask_path = Path(str(image_path).replace("_sat.jpg", "_mask.png"))

    if mask_path.exists():
        pairs.append({
            "image_path": str(image_path),
            "mask_path": str(mask_path)
        })

print(f"Total valid pairs found: {len(pairs)}")

# Shuffle pairs
random.shuffle(pairs)

# Split ratio
train_ratio = 0.8
train_size = int(len(pairs) * train_ratio)

train_pairs = pairs[:train_size]
val_pairs = pairs[train_size:]

# Create dataframes
train_df = pd.DataFrame(train_pairs)
val_df = pd.DataFrame(val_pairs)

# Save CSV files
train_csv_path = SPLITS_DIR / "train.csv"
val_csv_path = SPLITS_DIR / "val.csv"

train_df.to_csv(train_csv_path, index=False)
val_df.to_csv(val_csv_path, index=False)

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Train CSV saved at: {train_csv_path}")
print(f"Validation CSV saved at: {val_csv_path}")
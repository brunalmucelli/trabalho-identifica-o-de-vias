
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 256

VAL_CSV = Path("data/splits/val.csv")

MODEL_PATH = Path("models/unet_deepglobe_large_best.keras")

RESULTS_DIR = Path("results/predictions")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Number of validation samples to predict
NUM_SAMPLES = 5

# Threshold used to convert probability map into binary mask
THRESHOLD = 0.30


# ============================================================
# Custom loss and metric
# These are needed because the model was trained with custom functions
# ============================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true * y_pred)

    dice = (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )

    return dice


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Image loading
# ============================================================

def load_image_for_prediction(image_path):
    """
    Loads and preprocesses one satellite image for prediction.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    image_normalized = image_resized.astype(np.float32) / 255.0

    # Add batch dimension: (256, 256, 3) -> (1, 256, 256, 3)
    image_input = np.expand_dims(image_normalized, axis=0)

    return image_rgb, image_resized, image_input


def load_mask(mask_path):
    """
    Loads and preprocesses one ground truth mask.
    """

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    mask_resized = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    binary_mask = (mask_resized > 128).astype(np.uint8)

    return binary_mask


# ============================================================
# Visualization
# ============================================================

def create_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    """
    Creates an overlay of the predicted road mask on the satellite image.
    """

    overlay = image_rgb.copy()

    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def save_prediction_figure(
    image_resized,
    true_mask,
    prediction_probability,
    predicted_mask,
    overlay,
    output_path,
    sample_index
):
    """
    Saves a figure comparing:
        satellite image
        ground truth mask
        predicted probability map
        predicted binary mask
        overlay
    """

    plt.figure(figsize=(18, 8))

    plt.subplot(2, 3, 1)
    plt.title("Satellite Image")
    plt.imshow(image_resized)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(true_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Predicted Probability")
    plt.imshow(prediction_probability, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Predicted Binary Mask")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Prediction Overlay")
    plt.imshow(overlay)
    plt.axis("off")

    plt.suptitle(f"Validation Sample {sample_index}", fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("Loading validation CSV...")
    val_df = pd.read_csv(VAL_CSV)

    print(f"Validation samples available: {len(val_df)}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print(f"Loading model from: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "combined_loss": combined_loss,
            "dice_coefficient": dice_coefficient,
        }
    )

    print("Model loaded successfully.")

    # Select first validation samples
    samples = val_df.head(NUM_SAMPLES)

    for idx, row in samples.iterrows():
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        print(f"\nPredicting sample {idx}")
        print(f"Image: {image_path}")
        print(f"Mask: {mask_path}")

        original_image, image_resized, image_input = load_image_for_prediction(image_path)
        true_mask = load_mask(mask_path)

        # Predict probability map
        prediction = model.predict(image_input, verbose=0)

        # Shape: (1, 256, 256, 1) -> (256, 256)
        prediction_probability = prediction[0, :, :, 0]

        # Convert probability to binary mask
        predicted_mask = (prediction_probability >= THRESHOLD).astype(np.uint8)

        # Create overlay
        overlay = create_overlay(image_resized, predicted_mask)

        output_path = RESULTS_DIR / f"prediction_sample_{idx}.png"

        save_prediction_figure(
            image_resized=image_resized,
            true_mask=true_mask,
            prediction_probability=prediction_probability,
            predicted_mask=predicted_mask,
            overlay=overlay,
            output_path=output_path,
            sample_index=idx
        )

        print(f"Saved prediction at: {output_path}")

    print("\nPrediction process finished successfully!")


if __name__ == "__main__":
    main()

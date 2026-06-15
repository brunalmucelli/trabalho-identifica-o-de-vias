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
THRESHOLD = 0.30

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_deepglobe_clahe_best.keras")

RESULTS_DIR = Path("results/predictions_clahe")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 5


# ============================================================
# CLAHE preprocessing
# ============================================================

def apply_clahe_rgb(image_bgr):
    """
    Applies CLAHE to the luminance channel.

    OpenCV loads images in BGR.
    The image is converted to LAB.
    CLAHE is applied to the L channel.
    The image is converted back to RGB.
    """

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_clahe = clahe.apply(l_channel)

    lab_clahe = cv2.merge((l_clahe, a_channel, b_channel))

    image_rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    return image_rgb_clahe


# ============================================================
# Custom loss and metric used during training
# ============================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true * y_pred)

    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)


def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Loading helpers
# ============================================================

def load_image_for_prediction(image_path):
    """
    Loads original image, applies CLAHE and prepares model input.
    """

    image_bgr_original = cv2.imread(str(image_path))

    if image_bgr_original is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bgr_resized = cv2.resize(
        image_bgr_original,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image_rgb_original = cv2.cvtColor(image_bgr_resized, cv2.COLOR_BGR2RGB)

    image_rgb_clahe = apply_clahe_rgb(image_bgr_resized)

    image_normalized = image_rgb_clahe.astype(np.float32) / 255.0

    image_input = np.expand_dims(image_normalized, axis=0)

    return image_rgb_original, image_rgb_clahe, image_input


def load_mask(mask_path):
    """
    Loads ground truth mask.
    """

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    mask_resized = cv2.resize(
        mask,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    binary_mask = (mask_resized > 128).astype(np.uint8)

    return binary_mask


# ============================================================
# Visualization helpers
# ============================================================

def create_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    overlay = image_rgb.copy()
    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def save_prediction_figure(
    image_original,
    image_clahe,
    true_mask,
    prediction_probability,
    predicted_mask,
    overlay,
    output_path,
    sample_index
):
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 3, 1)
    plt.title("Original Satellite Image")
    plt.imshow(image_original)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("CLAHE Image")
    plt.imshow(image_clahe)
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Ground Truth Mask")
    plt.imshow(true_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Predicted Probability")
    plt.imshow(prediction_probability, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title(f"Predicted Binary Mask - T={THRESHOLD}")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("Prediction Overlay")
    plt.imshow(overlay)
    plt.axis("off")

    plt.suptitle(f"U-Net CLAHE Validation Sample {sample_index}", fontsize=14)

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

    samples = val_df.head(NUM_SAMPLES)

    for idx, row in samples.iterrows():
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        print(f"\nPredicting sample {idx}")
        print(f"Image: {image_path}")
        print(f"Mask: {mask_path}")

        image_original, image_clahe, image_input = load_image_for_prediction(image_path)
        true_mask = load_mask(mask_path)

        prediction = model.predict(image_input, verbose=0)

        prediction_probability = prediction[0, :, :, 0]
        predicted_mask = (prediction_probability >= THRESHOLD).astype(np.uint8)

        overlay = create_overlay(image_original, predicted_mask)

        output_path = RESULTS_DIR / f"prediction_clahe_sample_{idx}.png"

        save_prediction_figure(
            image_original=image_original,
            image_clahe=image_clahe,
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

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
THRESHOLD = 0.4

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_deepglobe_medium_best.keras")

RESULTS_DIR = Path("results/postprocessing")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 5

# Minimum connected component size.
# Smaller white regions will be removed.
MIN_COMPONENT_SIZE = 40

# Morphological kernel size.
# Increase to 5 if the mask is too fragmented.
KERNEL_SIZE = 3


# ============================================================
# Custom loss and metric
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
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    image_normalized = image_resized.astype(np.float32) / 255.0

    image_input = np.expand_dims(image_normalized, axis=0)

    return image_resized, image_input


def load_mask(mask_path):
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
# Post-processing
# ============================================================

def remove_small_components(binary_mask, min_size):
    """
    Removes small connected white components from a binary mask.
    """

    mask_uint8 = (binary_mask * 255).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_uint8,
        connectivity=8
    )

    cleaned_mask = np.zeros_like(binary_mask, dtype=np.uint8)

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]

        if area >= min_size:
            cleaned_mask[labels == label] = 1

    return cleaned_mask


def apply_morphology(binary_mask):
    """
    Applies morphological operations to refine the prediction.
    """

    mask_uint8 = (binary_mask * 255).astype(np.uint8)

    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    # Closing connects small gaps
    closed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Opening removes small noise
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    refined_mask = (opened > 0).astype(np.uint8)

    return refined_mask


def postprocess_mask(binary_mask):
    """
    Full post-processing pipeline.
    """

    cleaned = remove_small_components(binary_mask, MIN_COMPONENT_SIZE)
    refined = apply_morphology(cleaned)

    return refined


# ============================================================
# Visualization
# ============================================================

def create_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    overlay = image_rgb.copy()
    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def save_postprocessing_figure(
    image,
    true_mask,
    raw_prediction,
    refined_prediction,
    raw_overlay,
    refined_overlay,
    output_path,
    sample_index
):
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 3, 1)
    plt.title("Satellite Image")
    plt.imshow(image)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(true_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Raw Prediction")
    plt.imshow(raw_prediction, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Refined Prediction")
    plt.imshow(refined_prediction, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Raw Overlay")
    plt.imshow(raw_overlay)
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("Refined Overlay")
    plt.imshow(refined_overlay)
    plt.axis("off")

    plt.suptitle(f"Post-processing Sample {sample_index}", fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("Loading validation CSV...")
    val_df = pd.read_csv(VAL_CSV)

    print(f"Loading model: {MODEL_PATH}")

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

        print(f"\nProcessing sample {idx}")
        print(f"Image: {image_path}")
        print(f"Mask: {mask_path}")

        image_resized, image_input = load_image_for_prediction(image_path)
        true_mask = load_mask(mask_path)

        prediction = model.predict(image_input, verbose=0)
        probability_map = prediction[0, :, :, 0]

        raw_prediction = (probability_map >= THRESHOLD).astype(np.uint8)
        refined_prediction = postprocess_mask(raw_prediction)

        raw_overlay = create_overlay(image_resized, raw_prediction)
        refined_overlay = create_overlay(image_resized, refined_prediction)

        output_path = RESULTS_DIR / f"postprocessed_sample_{idx}.png"

        save_postprocessing_figure(
            image=image_resized,
            true_mask=true_mask,
            raw_prediction=raw_prediction,
            refined_prediction=refined_prediction,
            raw_overlay=raw_overlay,
            refined_overlay=refined_overlay,
            output_path=output_path,
            sample_index=idx
        )

        print(f"Saved post-processing result at: {output_path}")

    print("\nPost-processing finished successfully!")


if __name__ == "__main__":
    main()


from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 256
THRESHOLD = 0.4

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_deepglobe_large_best.keras")

RESULTS_DIR = Path("results/skeletonization")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 5

# Best post-processing found in the grid search
KERNEL_SIZE = 3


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
    Loads and preprocesses one satellite image for prediction.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    image_normalized = image_resized.astype(np.float32) / 255.0

    image_input = np.expand_dims(image_normalized, axis=0)

    return image_resized, image_input


def load_mask(mask_path):
    """
    Loads the ground truth mask.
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
# Post-processing
# ============================================================

def apply_closing(binary_mask):
    """
    Applies morphological closing.
    This was the best post-processing configuration found earlier.
    """

    mask_uint8 = (binary_mask * 255).astype(np.uint8)
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    closed = cv2.morphologyEx(
        mask_uint8,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    closed_binary = (closed > 0).astype(np.uint8)

    return closed_binary


# ============================================================
# Skeletonization
# ============================================================

def create_skeleton(binary_mask):
    """
    Converts a binary road mask into a one-pixel-wide skeleton.
    """

    # skimage expects boolean input
    mask_bool = binary_mask.astype(bool)

    skeleton_bool = skeletonize(mask_bool)

    skeleton = skeleton_bool.astype(np.uint8)

    return skeleton


# ============================================================
# Visualization helpers
# ============================================================

def create_mask_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    """
    Creates an overlay of a binary mask over the satellite image.
    """

    overlay = image_rgb.copy()
    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def create_skeleton_overlay(image_rgb, skeleton, color=(0, 255, 0)):
    """
    Draws the skeleton over the satellite image.
    Skeleton pixels are shown in green.
    """

    overlay = image_rgb.copy()

    # Make skeleton more visible by dilating it slightly only for visualization
    skeleton_uint8 = (skeleton * 255).astype(np.uint8)

    visualization_kernel = np.ones((2, 2), np.uint8)
    skeleton_visible = cv2.dilate(
        skeleton_uint8,
        visualization_kernel,
        iterations=1
    )

    overlay[skeleton_visible > 0] = color

    return overlay


def save_skeleton_figure(
    image,
    true_mask,
    predicted_mask,
    skeleton,
    mask_overlay,
    skeleton_overlay,
    output_path,
    sample_index
):
    """
    Saves a visual comparison figure.
    """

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
    plt.title("Final Predicted Mask")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Skeleton")
    plt.imshow(skeleton, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Mask Overlay")
    plt.imshow(mask_overlay)
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("Skeleton Overlay")
    plt.imshow(skeleton_overlay)
    plt.axis("off")

    plt.suptitle(f"Skeletonization Sample {sample_index}", fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("Loading validation CSV...")
    val_df = pd.read_csv(VAL_CSV)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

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

        # Predict probability map
        prediction = model.predict(image_input, verbose=0)
        probability_map = prediction[0, :, :, 0]

        # Threshold
        raw_prediction = (probability_map >= THRESHOLD).astype(np.uint8)

        # Best post-processing: closing only
        final_prediction = apply_closing(raw_prediction)

        # Skeletonization
        skeleton = create_skeleton(final_prediction)

        # Visual overlays
        mask_overlay = create_mask_overlay(
            image_rgb=image_resized,
            binary_mask=final_prediction,
            color=(255, 0, 0),
            alpha=0.35
        )

        skeleton_overlay = create_skeleton_overlay(
            image_rgb=image_resized,
            skeleton=skeleton,
            color=(0, 255, 0)
        )

        output_path = RESULTS_DIR / f"skeletonization_sample_{idx}.png"

        save_skeleton_figure(
            image=image_resized,
            true_mask=true_mask,
            predicted_mask=final_prediction,
            skeleton=skeleton,
            mask_overlay=mask_overlay,
            skeleton_overlay=skeleton_overlay,
            output_path=output_path,
            sample_index=idx
        )

        # Also save standalone masks for future graph extraction
        predicted_mask_path = RESULTS_DIR / f"predicted_mask_{idx}.png"
        skeleton_path = RESULTS_DIR / f"skeleton_{idx}.png"

        cv2.imwrite(
            str(predicted_mask_path),
            (final_prediction * 255).astype(np.uint8)
        )

        cv2.imwrite(
            str(skeleton_path),
            (skeleton * 255).astype(np.uint8)
        )

        print(f"Saved skeletonization figure at: {output_path}")
        print(f"Saved predicted mask at: {predicted_mask_path}")
        print(f"Saved skeleton mask at: {skeleton_path}")

    print("\nSkeletonization process finished successfully!")


if __name__ == "__main__":
    main()

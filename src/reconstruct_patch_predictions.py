from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PATCH_SIZE = 512
STRIDE = 512

THRESHOLD = 0.50

VAL_CSV = Path("data/splits/val.csv")

MODEL_PATH = Path("models/unet_efficientnetb0_512_patch_finetune_best.keras")

RESULTS_DIR = Path("results/reconstructed_patch_predictions")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Number of full validation images to reconstruct visually
NUM_IMAGES = 5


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
# Image helpers
# ============================================================

def pad_image_and_mask(image_rgb, mask, patch_size, stride):
    """
    Pads image and mask so the sliding window covers the full image.
    """

    height, width = mask.shape

    if height <= patch_size:
        padded_height = patch_size
    else:
        padded_height = int(np.ceil((height - patch_size) / stride) * stride + patch_size)

    if width <= patch_size:
        padded_width = patch_size
    else:
        padded_width = int(np.ceil((width - patch_size) / stride) * stride + patch_size)

    pad_bottom = padded_height - height
    pad_right = padded_width - width

    image_padded = cv2.copyMakeBorder(
        image_rgb,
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

    return image_padded, mask_padded, height, width


def load_full_image_and_mask(image_path, mask_path):
    image_bgr = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    binary_mask = (mask > 128).astype(np.uint8)

    return image_rgb, binary_mask


def predict_full_image_from_patches(model, image_rgb):
    """
    Predicts a full-size image by tiling it into patches,
    predicting each patch, and stitching the probability maps.
    """

    height, width, _ = image_rgb.shape

    dummy_mask = np.zeros((height, width), dtype=np.uint8)
    image_padded, _, original_height, original_width = pad_image_and_mask(
        image_rgb,
        dummy_mask,
        PATCH_SIZE,
        STRIDE
    )

    padded_height, padded_width, _ = image_padded.shape

    probability_sum = np.zeros((padded_height, padded_width), dtype=np.float32)
    count_map = np.zeros((padded_height, padded_width), dtype=np.float32)

    for y in range(0, padded_height - PATCH_SIZE + 1, STRIDE):
        for x in range(0, padded_width - PATCH_SIZE + 1, STRIDE):
            patch = image_padded[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            # Important:
            # EfficientNetB0 model expects 0-255 float input.
            # Do NOT divide by 255.
            patch_input = patch.astype(np.float32)
            patch_input = np.expand_dims(patch_input, axis=0)

            prediction = model.predict(patch_input, verbose=0)
            probability_patch = prediction[0, :, :, 0]

            probability_sum[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += probability_patch
            count_map[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1.0

    count_map[count_map == 0] = 1.0

    probability_map = probability_sum / count_map

    # Crop back to original size
    probability_map = probability_map[:original_height, :original_width]

    return probability_map


def create_overlay(image_rgb, binary_mask, color=(255, 0, 0), alpha=0.35):
    overlay = image_rgb.copy()
    overlay[binary_mask == 1] = color

    blended = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)

    return blended


def save_reconstruction_figure(
    image_rgb,
    true_mask,
    probability_map,
    predicted_mask,
    overlay,
    output_path,
    sample_index
):
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 3, 1)
    plt.title("Full Satellite Image")
    plt.imshow(image_rgb)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Ground Truth Mask")
    plt.imshow(true_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Reconstructed Probability")
    plt.imshow(probability_map, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title(f"Reconstructed Binary Mask - T={THRESHOLD}")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Prediction Overlay")
    plt.imshow(overlay)
    plt.axis("off")

    plt.suptitle(f"Patch Reconstruction - Validation Image {sample_index}", fontsize=14)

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

    samples = val_df.head(NUM_IMAGES)

    for sample_number, (idx, row) in enumerate(samples.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        print(f"\nReconstructing image {idx}")
        print(f"Image: {image_path}")
        print(f"Mask: {mask_path}")

        image_rgb, true_mask = load_full_image_and_mask(image_path, mask_path)

        probability_map = predict_full_image_from_patches(model, image_rgb)
        predicted_mask = (probability_map >= THRESHOLD).astype(np.uint8)

        overlay = create_overlay(image_rgb, predicted_mask)

        output_figure_path = RESULTS_DIR / f"reconstructed_prediction_{idx}.png"
        output_probability_path = RESULTS_DIR / f"reconstructed_probability_{idx}.png"
        output_mask_path = RESULTS_DIR / f"reconstructed_mask_{idx}.png"

        save_reconstruction_figure(
            image_rgb=image_rgb,
            true_mask=true_mask,
            probability_map=probability_map,
            predicted_mask=predicted_mask,
            overlay=overlay,
            output_path=output_figure_path,
            sample_index=idx
        )

        cv2.imwrite(
            str(output_probability_path),
            (probability_map * 255).astype(np.uint8)
        )

        cv2.imwrite(
            str(output_mask_path),
            (predicted_mask * 255).astype(np.uint8)
        )

        print(f"Saved figure at: {output_figure_path}")
        print(f"Saved probability map at: {output_probability_path}")
        print(f"Saved binary mask at: {output_mask_path}")

    print("\nPatch reconstruction finished successfully!")


if __name__ == "__main__":
    main()
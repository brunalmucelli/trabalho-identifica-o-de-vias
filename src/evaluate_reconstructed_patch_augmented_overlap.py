from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

PATCH_SIZE = 512

# Overlapping reconstruction
STRIDE = 256

# Best threshold found for patch reconstruction so far
THRESHOLD = 0.55

VAL_CSV = Path("data/splits/val.csv")

MODEL_PATH = Path("models/unet_efficientnetb0_512_patch_augmented_moredata_best.keras")

RESULTS_DIR = Path("results/evaluation_reconstructed_patch_augmented_overlap")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use 200 for faster evaluation.
# Use 800 or None for a more complete final evaluation.
MAX_EVAL_IMAGES = 200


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
    """
    Binary Crossentropy + Dice Loss.
    """

    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Loading helpers
# ============================================================

def load_full_image_and_mask(image_path, mask_path):
    """
    Loads one full satellite image and its corresponding full mask.
    """

    image_bgr = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    binary_mask = (mask > 128).astype(np.uint8)

    return image_rgb, binary_mask


def pad_image(image_rgb, patch_size, stride):
    """
    Pads image so sliding-window patches cover the full image.
    """

    height, width, _ = image_rgb.shape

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

    return image_padded, height, width


# ============================================================
# Patch reconstruction
# ============================================================

def predict_full_image_from_patches(model, image_rgb):
    """
    Predicts a full image by:
        1. padding the image
        2. extracting overlapping 512x512 patches
        3. predicting each patch
        4. averaging overlapping probability maps
        5. cropping back to original size
    """

    image_padded, original_height, original_width = pad_image(
        image_rgb=image_rgb,
        patch_size=PATCH_SIZE,
        stride=STRIDE
    )

    padded_height, padded_width, _ = image_padded.shape

    probability_sum = np.zeros((padded_height, padded_width), dtype=np.float32)
    count_map = np.zeros((padded_height, padded_width), dtype=np.float32)

    for y in range(0, padded_height - PATCH_SIZE + 1, STRIDE):
        for x in range(0, padded_width - PATCH_SIZE + 1, STRIDE):
            patch = image_padded[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

            # Important:
            # EfficientNetB0 model expects input in 0-255 float range.
            # Do NOT divide by 255.
            patch_input = patch.astype(np.float32)
            patch_input = np.expand_dims(patch_input, axis=0)

            prediction = model.predict(patch_input, verbose=0)
            probability_patch = prediction[0, :, :, 0]

            probability_sum[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += probability_patch
            count_map[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1.0

    count_map[count_map == 0] = 1.0

    probability_map = probability_sum / count_map

    # Crop back to original image size
    probability_map = probability_map[:original_height, :original_width]

    return probability_map


# ============================================================
# Metrics
# ============================================================

def compute_metrics(y_true, y_pred):
    """
    Computes pixel-level segmentation metrics.

    y_true:
        1 = road
        0 = background

    y_pred:
        1 = predicted road
        0 = predicted background
    """

    y_true = y_true.astype(np.uint8).flatten()
    y_pred = y_pred.astype(np.uint8).flatten()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    smooth = 1e-6

    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    accuracy = (tp + tn + smooth) / (tp + tn + fp + fn + smooth)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "binary_accuracy": accuracy,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# Main
# ============================================================

def main():
    print("Loading validation CSV...")
    val_df = pd.read_csv(VAL_CSV)

    if MAX_EVAL_IMAGES is not None:
        val_df = val_df.head(MAX_EVAL_IMAGES)

    print(f"Images to evaluate: {len(val_df)}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print(f"Loading augmented patch model: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "combined_loss": combined_loss,
            "dice_coefficient": dice_coefficient,
        }
    )

    print("Model loaded successfully.")

    results = []

    for sample_number, (idx, row) in enumerate(val_df.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image_rgb, true_mask = load_full_image_and_mask(image_path, mask_path)

        probability_map = predict_full_image_from_patches(model, image_rgb)
        predicted_mask = (probability_map >= THRESHOLD).astype(np.uint8)

        metrics = compute_metrics(true_mask, predicted_mask)

        metrics["sample_index"] = idx
        metrics["image_path"] = str(image_path)
        metrics["mask_path"] = str(mask_path)

        results.append(metrics)

        if sample_number % 25 == 0:
            print(f"Evaluated {sample_number} full images...")

    results_df = pd.DataFrame(results)

    output_csv = RESULTS_DIR / "evaluation_reconstructed_patch_augmented_overlap_metrics.csv"
    results_df.to_csv(output_csv, index=False)

    summary = results_df[
        ["dice", "iou", "precision", "recall", "binary_accuracy"]
    ].mean()

    summary_path = RESULTS_DIR / "evaluation_reconstructed_patch_augmented_overlap_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Reconstructed patch augmented model evaluation summary\n")
        file.write("=====================================================\n\n")
        file.write(f"Model: {MODEL_PATH}\n")
        file.write(f"Patch size: {PATCH_SIZE}\n")
        file.write(f"Stride: {STRIDE}\n")
        file.write(f"Threshold: {THRESHOLD}\n")
        file.write(f"Images evaluated: {len(results_df)}\n\n")

        for metric_name, metric_value in summary.items():
            file.write(f"{metric_name}: {metric_value:.4f}\n")

    print("\nEvaluation finished successfully!")
    print(f"Metrics CSV saved at: {output_csv}")
    print(f"Summary saved at: {summary_path}")

    print("\nAverage metrics:")
    print(summary)


if __name__ == "__main__":
    main()
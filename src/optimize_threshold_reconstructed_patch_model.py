from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

PATCH_SIZE = 512

# First threshold optimization without overlap
STRIDE = 512

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_efficientnetb0_512_patch_finetune_best.keras")

RESULTS_DIR = Path("results/threshold_optimization_reconstructed_patch_model")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use 200 for faster first run.
# Later, if needed, use 800 or None for a more complete evaluation.
MAX_EVAL_IMAGES = 200

THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]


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
    Predicts a full-size image by:
        1. padding image
        2. extracting patches
        3. predicting each patch
        4. stitching probability maps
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
    Computes segmentation metrics.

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

    print(f"Full images to evaluate: {len(val_df)}")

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

    # --------------------------------------------------------
    # Generate reconstructed probability maps once.
    # This avoids reconstructing for every threshold.
    # --------------------------------------------------------

    print("\nGenerating reconstructed probability maps...")

    probability_maps = []
    true_masks = []
    sample_paths = []

    for sample_number, (idx, row) in enumerate(val_df.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image_rgb, true_mask = load_full_image_and_mask(image_path, mask_path)

        probability_map = predict_full_image_from_patches(model, image_rgb)

        probability_maps.append(probability_map)
        true_masks.append(true_mask)

        sample_paths.append({
            "sample_index": idx,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        })

        if sample_number % 25 == 0:
            print(f"Generated reconstructed predictions for {sample_number} images...")

    print("Reconstructed probability maps generated successfully.")

    # --------------------------------------------------------
    # Evaluate each threshold
    # --------------------------------------------------------

    detailed_results = []
    summary_results = []

    for threshold in THRESHOLDS:
        print(f"\nEvaluating threshold: {threshold}")

        threshold_metrics = []

        for i in range(len(probability_maps)):
            probability_map = probability_maps[i]
            true_mask = true_masks[i]

            predicted_mask = (probability_map >= threshold).astype(np.uint8)

            metrics = compute_metrics(true_mask, predicted_mask)

            metrics["threshold"] = threshold
            metrics["sample_index"] = sample_paths[i]["sample_index"]
            metrics["image_path"] = sample_paths[i]["image_path"]
            metrics["mask_path"] = sample_paths[i]["mask_path"]

            detailed_results.append(metrics)
            threshold_metrics.append(metrics)

        threshold_df = pd.DataFrame(threshold_metrics)

        summary_row = {
            "threshold": threshold,
            "mean_dice": threshold_df["dice"].mean(),
            "mean_iou": threshold_df["iou"].mean(),
            "mean_precision": threshold_df["precision"].mean(),
            "mean_recall": threshold_df["recall"].mean(),
            "mean_binary_accuracy": threshold_df["binary_accuracy"].mean(),
            "mean_tp": threshold_df["tp"].mean(),
            "mean_tn": threshold_df["tn"].mean(),
            "mean_fp": threshold_df["fp"].mean(),
            "mean_fn": threshold_df["fn"].mean(),
        }

        summary_results.append(summary_row)

        print(
            f"Threshold {threshold:.2f} | "
            f"Dice: {summary_row['mean_dice']:.4f} | "
            f"IoU: {summary_row['mean_iou']:.4f} | "
            f"Precision: {summary_row['mean_precision']:.4f} | "
            f"Recall: {summary_row['mean_recall']:.4f} | "
            f"Accuracy: {summary_row['mean_binary_accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    detailed_df = pd.DataFrame(detailed_results)
    summary_df = pd.DataFrame(summary_results)

    summary_df_sorted = summary_df.sort_values(
        by="mean_dice",
        ascending=False
    )

    detailed_csv = RESULTS_DIR / "threshold_reconstructed_patch_detailed_metrics.csv"
    summary_csv = RESULTS_DIR / "threshold_reconstructed_patch_summary.csv"
    summary_txt = RESULTS_DIR / "threshold_reconstructed_patch_summary.txt"

    detailed_df.to_csv(detailed_csv, index=False)
    summary_df_sorted.to_csv(summary_csv, index=False)

    best_row = summary_df_sorted.iloc[0]

    with open(summary_txt, "w", encoding="utf-8") as file:
        file.write("Threshold optimization - reconstructed patch model\n")
        file.write("=================================================\n\n")
        file.write(f"Model: {MODEL_PATH}\n")
        file.write(f"Patch size: {PATCH_SIZE}\n")
        file.write(f"Stride: {STRIDE}\n")
        file.write(f"Images evaluated: {len(val_df)}\n\n")

        file.write("Best threshold by mean Dice\n")
        file.write("---------------------------\n")
        file.write(f"Threshold: {best_row['threshold']:.2f}\n")
        file.write(f"Mean Dice: {best_row['mean_dice']:.4f}\n")
        file.write(f"Mean IoU: {best_row['mean_iou']:.4f}\n")
        file.write(f"Mean Precision: {best_row['mean_precision']:.4f}\n")
        file.write(f"Mean Recall: {best_row['mean_recall']:.4f}\n")
        file.write(f"Mean Binary Accuracy: {best_row['mean_binary_accuracy']:.4f}\n\n")

        file.write("All thresholds sorted by Dice\n")
        file.write("-----------------------------\n")

        for _, row in summary_df_sorted.iterrows():
            file.write(
                f"threshold={row['threshold']:.2f}, "
                f"dice={row['mean_dice']:.4f}, "
                f"iou={row['mean_iou']:.4f}, "
                f"precision={row['mean_precision']:.4f}, "
                f"recall={row['mean_recall']:.4f}, "
                f"accuracy={row['mean_binary_accuracy']:.4f}\n"
            )

    print("\nThreshold optimization finished successfully!")
    print(f"Detailed metrics saved at: {detailed_csv}")
    print(f"Summary CSV saved at: {summary_csv}")
    print(f"Summary TXT saved at: {summary_txt}")

    print("\nBest thresholds sorted by Dice:")
    print(
        summary_df_sorted[
            [
                "threshold",
                "mean_dice",
                "mean_iou",
                "mean_precision",
                "mean_recall",
                "mean_binary_accuracy",
            ]
        ]
    )


if __name__ == "__main__":
    main()

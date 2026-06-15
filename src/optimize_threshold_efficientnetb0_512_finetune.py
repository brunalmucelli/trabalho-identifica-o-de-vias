from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 512

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_efficientnetb0_512_finetune_best.keras")

RESULTS_DIR = Path("results/threshold_optimization_efficientnetb0_512_finetune")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use 200 for faster testing.
# Later, if needed, use 400 or None for full validation.
MAX_EVAL_SAMPLES = 200

# Since current recall is high and precision is lower,
# we test thresholds around and above 0.30.
THRESHOLDS = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]


# ============================================================
# Custom loss and metric used during training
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
    """
    Binary Crossentropy + Dice Loss.
    """

    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    d_loss = dice_loss(y_true, y_pred)

    return bce + d_loss


# ============================================================
# Loading helpers
# ============================================================

def load_image(image_path):
    """
    Loads and preprocesses one satellite image.

    Important:
        This model was trained with EfficientNetB0 from tf.keras.
        EfficientNetB0 includes internal preprocessing.
        Therefore, the input image must stay in 0-255 float range.
        Do NOT divide by 255.
    """

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    image_resized = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image_float = image_resized.astype(np.float32)

    image_input = np.expand_dims(image_float, axis=0)

    return image_input


def load_mask(mask_path):
    """
    Loads and binarizes the ground truth mask.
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

    if MAX_EVAL_SAMPLES is not None:
        val_df = val_df.head(MAX_EVAL_SAMPLES)

    print(f"Samples to evaluate: {len(val_df)}")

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
    # Generate probability maps once.
    # This avoids running model.predict again for each threshold.
    # --------------------------------------------------------

    print("\nGenerating probability maps...")

    probability_maps = []
    true_masks = []
    sample_paths = []

    for sample_number, (idx, row) in enumerate(val_df.iterrows(), start=1):
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image_input = load_image(image_path)
        true_mask = load_mask(mask_path)

        prediction = model.predict(image_input, verbose=0)
        probability_map = prediction[0, :, :, 0]

        probability_maps.append(probability_map)
        true_masks.append(true_mask)

        sample_paths.append({
            "sample_index": idx,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        })

        if sample_number % 50 == 0:
            print(f"Generated predictions for {sample_number} samples...")

    print("Probability maps generated successfully.")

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

    detailed_csv = RESULTS_DIR / "threshold_efficientnetb0_512_finetune_detailed_metrics.csv"
    summary_csv = RESULTS_DIR / "threshold_efficientnetb0_512_finetune_summary.csv"
    summary_txt = RESULTS_DIR / "threshold_efficientnetb0_512_finetune_summary.txt"

    detailed_df.to_csv(detailed_csv, index=False)
    summary_df_sorted.to_csv(summary_csv, index=False)

    best_row = summary_df_sorted.iloc[0]

    with open(summary_txt, "w", encoding="utf-8") as file:
        file.write("Threshold optimization summary - EfficientNetB0 512 Fine-tuned\n")
        file.write("==============================================================\n\n")
        file.write(f"Model: {MODEL_PATH}\n")
        file.write(f"Samples evaluated: {len(val_df)}\n\n")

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

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

IMG_SIZE = 256
THRESHOLD = 0.4

VAL_CSV = Path("data/splits/val.csv")
MODEL_PATH = Path("models/unet_deepglobe_medium_best.keras")

RESULTS_DIR = Path("results/evaluation_postprocessed")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use None to evaluate all validation samples.
# For a faster test, use 400.
MAX_EVAL_SAMPLES = 400

# Post-processing parameters
MIN_COMPONENT_SIZE = 30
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

def load_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    image_normalized = image_resized.astype(np.float32) / 255.0

    image_input = np.expand_dims(image_normalized, axis=0)

    return image_input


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
# Post-processing functions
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
    Applies only morphological closing.
    This connects small gaps while preserving thin road segments better.
    """

    mask_uint8 = (binary_mask * 255).astype(np.uint8)

    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    # Only closing: connects small gaps without removing thin roads aggressively
    closed = cv2.morphologyEx(
        mask_uint8,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    refined_mask = (closed > 0).astype(np.uint8)

    return refined_mask



def postprocess_mask(binary_mask):
    """
    Full post-processing pipeline.
    """

    cleaned = remove_small_components(binary_mask, MIN_COMPONENT_SIZE)
    refined = apply_morphology(cleaned)

    return refined


# ============================================================
# Metrics
# ============================================================

def compute_metrics(y_true, y_pred):
    """
    y_true and y_pred must be binary arrays:
        1 = road
        0 = background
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

    print(f"Loading model: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "combined_loss": combined_loss,
            "dice_coefficient": dice_coefficient,
        }
    )

    print("Model loaded successfully.")

    results = []

    for idx, row in val_df.iterrows():
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image_input = load_image(image_path)
        true_mask = load_mask(mask_path)

        prediction = model.predict(image_input, verbose=0)
        probability_map = prediction[0, :, :, 0]

        raw_prediction = (probability_map >= THRESHOLD).astype(np.uint8)
        refined_prediction = postprocess_mask(raw_prediction)

        raw_metrics = compute_metrics(true_mask, raw_prediction)
        refined_metrics = compute_metrics(true_mask, refined_prediction)

        result_row = {
            "sample_index": idx,
            "image_path": str(image_path),
            "mask_path": str(mask_path),

            "raw_dice": raw_metrics["dice"],
            "raw_iou": raw_metrics["iou"],
            "raw_precision": raw_metrics["precision"],
            "raw_recall": raw_metrics["recall"],
            "raw_binary_accuracy": raw_metrics["binary_accuracy"],

            "post_dice": refined_metrics["dice"],
            "post_iou": refined_metrics["iou"],
            "post_precision": refined_metrics["precision"],
            "post_recall": refined_metrics["recall"],
            "post_binary_accuracy": refined_metrics["binary_accuracy"],

            "raw_tp": raw_metrics["tp"],
            "raw_tn": raw_metrics["tn"],
            "raw_fp": raw_metrics["fp"],
            "raw_fn": raw_metrics["fn"],

            "post_tp": refined_metrics["tp"],
            "post_tn": refined_metrics["tn"],
            "post_fp": refined_metrics["fp"],
            "post_fn": refined_metrics["fn"],
        }

        results.append(result_row)

        if (len(results) % 50) == 0:
            print(f"Evaluated {len(results)} samples...")

    results_df = pd.DataFrame(results)

    output_csv = RESULTS_DIR / "evaluation_postprocessed_metrics.csv"
    results_df.to_csv(output_csv, index=False)

    raw_summary = results_df[
        [
            "raw_dice",
            "raw_iou",
            "raw_precision",
            "raw_recall",
            "raw_binary_accuracy",
        ]
    ].mean()

    post_summary = results_df[
        [
            "post_dice",
            "post_iou",
            "post_precision",
            "post_recall",
            "post_binary_accuracy",
        ]
    ].mean()

    summary_path = RESULTS_DIR / "evaluation_postprocessed_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Post-processed evaluation summary\n")
        file.write("=================================\n\n")
        file.write(f"Model: {MODEL_PATH}\n")
        file.write(f"Threshold: {THRESHOLD}\n")
        file.write(f"Samples evaluated: {len(results_df)}\n")
        file.write(f"MIN_COMPONENT_SIZE: {MIN_COMPONENT_SIZE}\n")
        file.write(f"KERNEL_SIZE: {KERNEL_SIZE}\n\n")

        file.write("Raw prediction metrics\n")
        file.write("----------------------\n")
        for metric_name, metric_value in raw_summary.items():
            file.write(f"{metric_name}: {metric_value:.4f}\n")

        file.write("\nPost-processed prediction metrics\n")
        file.write("---------------------------------\n")
        for metric_name, metric_value in post_summary.items():
            file.write(f"{metric_name}: {metric_value:.4f}\n")

        file.write("\nMetric differences: post - raw\n")
        file.write("------------------------------\n")

        metric_pairs = [
            ("dice", "raw_dice", "post_dice"),
            ("iou", "raw_iou", "post_iou"),
            ("precision", "raw_precision", "post_precision"),
            ("recall", "raw_recall", "post_recall"),
            ("binary_accuracy", "raw_binary_accuracy", "post_binary_accuracy"),
        ]

        for name, raw_col, post_col in metric_pairs:
            diff = results_df[post_col].mean() - results_df[raw_col].mean()
            file.write(f"{name}: {diff:.4f}\n")

    print("\nEvaluation finished successfully!")
    print(f"Metrics CSV saved at: {output_csv}")
    print(f"Summary saved at: {summary_path}")

    print("\nRaw prediction average metrics:")
    print(raw_summary)

    print("\nPost-processed prediction average metrics:")
    print(post_summary)

    print("\nDifferences: post - raw")
    print(post_summary.values - raw_summary.values)


if __name__ == "__main__":
    main()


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
MODEL_PATH = Path("models/unet_deepglobe_large_best.keras")

RESULTS_DIR = Path("results/postprocessing_grid")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use None to evaluate all validation samples.
# Use 400 for a faster comparison.
MAX_EVAL_SAMPLES = 400

KERNEL_SIZE = 3


# ============================================================
# Post-processing configurations to compare
# ============================================================

POSTPROCESSING_CONFIGS = [
    {
        "name": "raw_no_postprocessing",
        "use_remove_small_components": False,
        "min_component_size": None,
        "use_closing": False,
        "use_opening": False,
    },
    {
        "name": "closing_only",
        "use_remove_small_components": False,
        "min_component_size": None,
        "use_closing": True,
        "use_opening": False,
    },
    {
        "name": "min10_closing",
        "use_remove_small_components": True,
        "min_component_size": 10,
        "use_closing": True,
        "use_opening": False,
    },
    {
        "name": "min20_closing",
        "use_remove_small_components": True,
        "min_component_size": 20,
        "use_closing": True,
        "use_opening": False,
    },
    {
        "name": "min40_closing",
        "use_remove_small_components": True,
        "min_component_size": 40,
        "use_closing": True,
        "use_opening": False,
    },
    {
        "name": "min80_closing",
        "use_remove_small_components": True,
        "min_component_size": 80,
        "use_closing": True,
        "use_opening": False,
    },
    {
        "name": "min20_closing_opening",
        "use_remove_small_components": True,
        "min_component_size": 20,
        "use_closing": True,
        "use_opening": True,
    },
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


def apply_closing(binary_mask):
    """
    Morphological closing connects small gaps.
    """

    mask_uint8 = (binary_mask * 255).astype(np.uint8)

    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    closed = cv2.morphologyEx(
        mask_uint8,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return (closed > 0).astype(np.uint8)


def apply_opening(binary_mask):
    """
    Morphological opening removes small noise.
    Warning: it can also remove thin roads.
    """

    mask_uint8 = (binary_mask * 255).astype(np.uint8)

    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    opened = cv2.morphologyEx(
        mask_uint8,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    return (opened > 0).astype(np.uint8)


def apply_postprocessing(binary_mask, config):
    """
    Applies a post-processing configuration.
    """

    processed = binary_mask.copy()

    if config["use_remove_small_components"]:
        processed = remove_small_components(
            processed,
            config["min_component_size"]
        )

    if config["use_closing"]:
        processed = apply_closing(processed)

    if config["use_opening"]:
        processed = apply_opening(processed)

    return processed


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

    detailed_results = []
    summary_results = []

    for config in POSTPROCESSING_CONFIGS:
        config_name = config["name"]

        print(f"\nEvaluating configuration: {config_name}")

        config_metrics = []

        for sample_number, (idx, row) in enumerate(val_df.iterrows(), start=1):
            image_path = Path(row["image_path"])
            mask_path = Path(row["mask_path"])

            image_input = load_image(image_path)
            true_mask = load_mask(mask_path)

            prediction = model.predict(image_input, verbose=0)
            probability_map = prediction[0, :, :, 0]

            raw_prediction = (probability_map >= THRESHOLD).astype(np.uint8)

            processed_prediction = apply_postprocessing(
                raw_prediction,
                config
            )

            metrics = compute_metrics(true_mask, processed_prediction)

            metrics["config_name"] = config_name
            metrics["sample_index"] = idx
            metrics["image_path"] = str(image_path)
            metrics["mask_path"] = str(mask_path)

            detailed_results.append(metrics)
            config_metrics.append(metrics)

            if sample_number % 50 == 0:
                print(f"  Evaluated {sample_number} samples...")

        config_df = pd.DataFrame(config_metrics)

        summary_row = {
            "config_name": config_name,
            "threshold": THRESHOLD,
            "kernel_size": KERNEL_SIZE,
            "use_remove_small_components": config["use_remove_small_components"],
            "min_component_size": config["min_component_size"],
            "use_closing": config["use_closing"],
            "use_opening": config["use_opening"],
            "mean_dice": config_df["dice"].mean(),
            "mean_iou": config_df["iou"].mean(),
            "mean_precision": config_df["precision"].mean(),
            "mean_recall": config_df["recall"].mean(),
            "mean_binary_accuracy": config_df["binary_accuracy"].mean(),
        }

        summary_results.append(summary_row)

        print(
            f"  Dice: {summary_row['mean_dice']:.4f} | "
            f"IoU: {summary_row['mean_iou']:.4f} | "
            f"Precision: {summary_row['mean_precision']:.4f} | "
            f"Recall: {summary_row['mean_recall']:.4f}"
        )

    detailed_df = pd.DataFrame(detailed_results)
    summary_df = pd.DataFrame(summary_results)

    # Sort by Dice, descending
    summary_df = summary_df.sort_values(
        by="mean_dice",
        ascending=False
    )

    detailed_csv = RESULTS_DIR / "postprocessing_grid_detailed_metrics.csv"
    summary_csv = RESULTS_DIR / "postprocessing_grid_summary.csv"
    summary_txt = RESULTS_DIR / "postprocessing_grid_summary.txt"

    detailed_df.to_csv(detailed_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    with open(summary_txt, "w", encoding="utf-8") as file:
        file.write("Post-processing grid evaluation\n")
        file.write("===============================\n\n")
        file.write(f"Model: {MODEL_PATH}\n")
        file.write(f"Threshold: {THRESHOLD}\n")
        file.write(f"Samples evaluated: {len(val_df)}\n")
        file.write(f"Kernel size: {KERNEL_SIZE}\n\n")

        file.write("Results sorted by mean Dice\n")
        file.write("---------------------------\n\n")

        for _, row in summary_df.iterrows():
            file.write(f"Configuration: {row['config_name']}\n")
            file.write(f"  mean_dice: {row['mean_dice']:.4f}\n")
            file.write(f"  mean_iou: {row['mean_iou']:.4f}\n")
            file.write(f"  mean_precision: {row['mean_precision']:.4f}\n")
            file.write(f"  mean_recall: {row['mean_recall']:.4f}\n")
            file.write(f"  mean_binary_accuracy: {row['mean_binary_accuracy']:.4f}\n")
            file.write(f"  min_component_size: {row['min_component_size']}\n")
            file.write(f"  use_closing: {row['use_closing']}\n")
            file.write(f"  use_opening: {row['use_opening']}\n")
            file.write("\n")

    print("\nGrid evaluation finished successfully!")
    print(f"Detailed metrics saved at: {detailed_csv}")
    print(f"Summary CSV saved at: {summary_csv}")
    print(f"Summary TXT saved at: {summary_txt}")

    print("\nBest configurations sorted by Dice:")
    print(
        summary_df[
            [
                "config_name",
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
